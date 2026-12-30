#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace mydets
{

// Model information

// Metadata that MyDets writes in an onnx file
struct ModelInfo
{
    cv::Size input_size;
    std::vector<int> strides;
    std::string head;

    // Read the metadata of an onnx file
    // dynamic_size: size to use when the input size of the onnx file is dynamic
    static ModelInfo read(const std::filesystem::path& onnx_path, cv::Size dynamic_size)
    {
        std::ifstream file(onnx_path, std::ios::binary);

        if (!file)
            throw std::runtime_error("cannot open " + onnx_path.string());

        std::string message(std::filesystem::file_size(onnx_path), '\0');
        file.read(message.data(), message.size());
        std::map<std::string, std::string> metadata;

        // An onnx file is a protobuf message, with the metadata in the field 14 as pairs of a key and a value
        for (const std::string& pair : read_fields(message, 14))
        {
            const std::string key = read_fields(pair, 1).at(0);
            const std::string value = read_fields(pair, 2).at(0);
            metadata[key] = value;
        }

        ModelInfo info;
        info.input_size = dynamic_size;
        info.strides = read_list(metadata.at("strides"));
        info.head = metadata.at("head");

        if (metadata.at("image_size") != "dynamic")
        {
            const std::vector<int> image_size = read_list(metadata.at("image_size"));
            info.input_size = cv::Size(image_size.at(0), image_size.at(1));
        }

        return info;
    }

    // Read the values of a field in a protobuf message, which must hold a string or a message
    static std::vector<std::string> read_fields(const std::string& message, uint64_t number)
    {
        std::vector<std::string> values;
        uint64_t position = 0;

        while (position < message.size())
        {
            uint64_t tag = 0;
            uint64_t value = 0;
            std::tie(tag, position) = read_integer(message, position);
            std::tie(value, position) = read_integer(message, position);

            // The type is in the lower 3 bits, where 2 is a string or a message and the integer is its length
            if ((tag & 7) == 2)
            {
                if (tag >> 3 == number)
                    values.push_back(message.substr(position, value));

                position += value;
            }
        }

        return values;
    }

    // Read an integer in a protobuf message, stored as 7 bits per byte, and the position after it
    static std::pair<uint64_t, uint64_t> read_integer(const std::string& message, uint64_t position)
    {
        uint64_t value = 0;
        int shift = 0;

        while (static_cast<uint8_t>(message.at(position)) >= 0x80)
        {
            value |= static_cast<uint64_t>(message.at(position) & 0x7F) << shift;
            position += 1;
            shift += 7;
        }

        return {value | static_cast<uint64_t>(message.at(position)) << shift, position + 1};
    }

    // Read a list of integers such as "[8, 16, 32]"
    static std::vector<int> read_list(std::string text)
    {
        std::replace_if(text.begin(), text.end(), [](char c) { return c < '0' || c > '9'; }, ' ');
        std::istringstream stream(text);
        return std::vector<int>(std::istream_iterator<int>(stream), std::istream_iterator<int>());
    }
};

// Preprocessing

// Preprocessing steps of an image
class Preprocess
{
public:
    // Resize an image keeping its aspect ratio, and pad it with gray to the input size
    // Returns the padded image, and the scale and the offset that the image got, each as (x, y, x, y)
    static std::tuple<cv::Mat, cv::Vec4f, cv::Vec4f> letterbox(const cv::Mat& image, cv::Size input_size)
    {
        const int width = input_size.width;
        const int height = input_size.height;
        int new_width = image.cols * height / image.rows;
        int new_height = height;

        if (width * image.rows < height * image.cols)
        {
            new_width = width;
            new_height = image.rows * width / image.cols;
        }

        const int left = (width - new_width) / 2;
        const int top = (height - new_height) / 2;
        cv::Mat padded(height, width, CV_8UC3, cv::Scalar(128, 128, 128));
        cv::Mat region = padded(cv::Rect(left, top, new_width, new_height));
        cv::resize(image, region, region.size(), 0, 0, cv::INTER_LINEAR);

        const float scale_x = static_cast<float>(new_width) / image.cols;
        const float scale_y = static_cast<float>(new_height) / image.rows;
        const cv::Vec4f scale(scale_x, scale_y, scale_x, scale_y);
        const cv::Vec4i offset(left, top, left, top);
        return {padded, scale, offset};
    }

    // Convert a BGR image to RGB float of shape (1, 3, height, width)
    static cv::Mat to_nchw(const cv::Mat& image)
    {
        const std::vector<int> shape = {1, 3, image.rows, image.cols};
        cv::Mat model_input(shape, CV_32F);

        for (int y = 0; y < image.rows; ++y)
        {
            const cv::Vec3b* bgr = image.ptr<cv::Vec3b>(y);
            float* red = model_input.ptr<float>(0, 0, y);
            float* green = model_input.ptr<float>(0, 1, y);
            float* blue = model_input.ptr<float>(0, 2, y);

            for (int x = 0; x < image.cols; ++x)
            {
                red[x] = bgr[x][2];
                green[x] = bgr[x][1];
                blue[x] = bgr[x][0];
            }
        }

        return model_input;
    }
};

// Inference

// Interface of a backend that runs the model
class Backend
{
public:
    virtual ~Backend() = default;

    // Convert an onnx file to the model format of the backend
    virtual void build(const std::filesystem::path& onnx_path) = 0;

    // Load the converted model on the device
    virtual void load() = 0;

    // Run the model and return its raw outputs by name
    // model_input: RGB float of shape (1, 3, height, width), with values in [0, 255]
    virtual std::map<std::string, cv::Mat> run(const cv::Mat& model_input) = 0;
};

// Postprocessing

// Postprocessing steps of the model outputs
class Postprocess
{
public:
    // Boxes as xyxy in pixels of the model input, scores and labels, from the highest score
    using Decoded = std::tuple<std::vector<cv::Vec4f>, std::vector<float>, std::vector<int>>;

    // Decode the outputs of RTMDetSepNormLike, whose points predict the distances to the four sides of their box
    static Decoded decode_rtmdet(const std::map<std::string, cv::Mat>& model_outputs, const ModelInfo& info,
                                 float score_threshold, float nms_iou = 0.65f, int max_detections = 300)
    {
        const float width = static_cast<float>(info.input_size.width);
        const float height = static_cast<float>(info.input_size.height);
        std::vector<cv::Vec4f> boxes;
        std::vector<float> scores;
        std::vector<int> labels;
        boxes.reserve(max_detections);
        scores.reserve(max_detections);
        labels.reserve(max_detections);

        // The threshold before the sigmoid
        const float logit_threshold = std::log(score_threshold / (1 - score_threshold));

        for (size_t i = 0; i < info.strides.size(); ++i)
        {
            const cv::Mat& cls = model_outputs.at("cls_" + std::to_string(i));
            const cv::Mat& reg = model_outputs.at("reg_" + std::to_string(i));

            for (int label = 0; label < cls.size[1]; ++label)
            {
                for (int row = 0; row < cls.size[2]; ++row)
                {
                    const float* logits = cls.ptr<float>(0, label, row);

                    for (int column = 0; column < cls.size[3]; ++column)
                    {
                        // Decode only the points above the threshold
                        if (logits[column] <= logit_threshold)
                            continue;

                        const int x = column * info.strides[i];
                        const int y = row * info.strides[i];
                        const float x1 = std::clamp(x - reg.ptr<float>(0, 0, row)[column], 0.0f, width);
                        const float y1 = std::clamp(y - reg.ptr<float>(0, 1, row)[column], 0.0f, height);
                        const float x2 = std::clamp(x + reg.ptr<float>(0, 2, row)[column], 0.0f, width);
                        const float y2 = std::clamp(y + reg.ptr<float>(0, 3, row)[column], 0.0f, height);

                        // Boxes without area are not objects
                        if (x2 <= x1 || y2 <= y1)
                            continue;

                        boxes.emplace_back(x1, y1, x2, y2);
                        scores.push_back(1 / (1 + std::exp(-logits[column])));
                        labels.push_back(label);
                    }
                }
            }
        }

        const std::vector<int> keep = nms(boxes, scores, labels, nms_iou);
        return select(boxes, scores, labels, keep, max_detections);
    }

    // Decode the outputs of DFINEDecoderLike, whose queries predict one box each, without NMS
    static Decoded decode_dfine(const std::map<std::string, cv::Mat>& model_outputs, const ModelInfo& info,
                                float score_threshold, int max_detections = 300)
    {
        const int width = info.input_size.width;
        const int height = info.input_size.height;
        const cv::Mat& logits = model_outputs.at("logits");
        const cv::Mat& queries = model_outputs.at("boxes");
        std::vector<cv::Vec4f> boxes;
        std::vector<float> scores;
        std::vector<int> labels;
        boxes.reserve(max_detections);
        scores.reserve(max_detections);
        labels.reserve(max_detections);

        for (int query = 0; query < logits.size[1]; ++query)
        {
            const float* query_logits = logits.ptr<float>(0, query);
            const float* box = queries.ptr<float>(0, query);

            for (int label = 0; label < logits.size[2]; ++label)
            {
                const float score = 1 / (1 + std::exp(-query_logits[label]));

                if (score <= score_threshold)
                    continue;

                // Normalized cxcywh to xyxy in pixels
                const float x1 = (box[0] - box[2] / 2) * width;
                const float y1 = (box[1] - box[3] / 2) * height;
                const float x2 = (box[0] + box[2] / 2) * width;
                const float y2 = (box[1] + box[3] / 2) * height;

                boxes.emplace_back(x1, y1, x2, y2);
                scores.push_back(score);
                labels.push_back(label);
            }
        }

        // Highest scores
        const std::vector<int> order = sort_scores(scores);
        return select(boxes, scores, labels, order, max_detections);
    }

    // Decode the outputs of MyTinyHead, whose cells predict the objectness, the box and the classes of one object each
    static Decoded decode_mytiny(const std::map<std::string, cv::Mat>& model_outputs, const ModelInfo& info,
                                 float score_threshold, float nms_iou = 0.65f, int max_detections = 300)
    {
        // obj: (1, 1, rows, columns), raw: (1, 4, rows, columns), cls: (1, classes, rows, columns)
        const cv::Mat& obj = model_outputs.at("obj");
        const cv::Mat& raw = model_outputs.at("boxes");
        const cv::Mat& cls = model_outputs.at("cls");
        const int rows = obj.size[2];
        const int columns = obj.size[3];
        const float cell_width = static_cast<float>(info.input_size.width) / columns;
        const float cell_height = static_cast<float>(info.input_size.height) / rows;
        std::vector<cv::Vec4f> boxes;
        std::vector<float> scores;
        std::vector<int> labels;
        boxes.reserve(max_detections);
        scores.reserve(max_detections);
        labels.reserve(max_detections);

        for (int row = 0; row < rows; ++row)
        {
            for (int column = 0; column < columns; ++column)
            {
                const float objectness = sigmoid(obj.ptr<float>(0, 0, row)[column]);

                // The score is never above the objectness
                if (objectness <= score_threshold)
                    continue;

                // Best class
                int label = 0;

                for (int i = 1; i < cls.size[1]; ++i)
                {
                    if (cls.ptr<float>(0, i, row)[column] > cls.ptr<float>(0, label, row)[column])
                        label = i;
                }

                // Probability of the best class by the softmax
                const float best_logit = cls.ptr<float>(0, label, row)[column];
                float sum = 0.0f;

                for (int i = 0; i < cls.size[1]; ++i)
                    sum += std::exp(cls.ptr<float>(0, i, row)[column] - best_logit);

                const float score = objectness / sum;

                if (score <= score_threshold)
                    continue;

                // Offset of the center in the cell and normalized size to xyxy in pixels
                const float center_x = (column + sigmoid(raw.ptr<float>(0, 0, row)[column])) * cell_width;
                const float center_y = (row + sigmoid(raw.ptr<float>(0, 1, row)[column])) * cell_height;
                const float box_width = sigmoid(raw.ptr<float>(0, 2, row)[column]) * info.input_size.width;
                const float box_height = sigmoid(raw.ptr<float>(0, 3, row)[column]) * info.input_size.height;
                const float x1 = center_x - box_width / 2;
                const float y1 = center_y - box_height / 2;

                boxes.emplace_back(x1, y1, x1 + box_width, y1 + box_height);
                scores.push_back(score);
                labels.push_back(label);
            }
        }

        const std::vector<int> keep = nms(boxes, scores, labels, nms_iou);
        return select(boxes, scores, labels, keep, max_detections);
    }

    // Keep the highest score among the overlapping boxes of a class
    // Returns the indices of the kept boxes, from the highest score
    static std::vector<int> nms(const std::vector<cv::Vec4f>& boxes, const std::vector<float>& scores,
                                const std::vector<int>& labels, float iou_threshold)
    {
        std::vector<int> keep;
        keep.reserve(boxes.size());

        for (const int index : sort_scores(scores))
        {
            const cv::Vec4f& box = boxes[index];
            const float area = (box[2] - box[0]) * (box[3] - box[1]);
            bool is_overlapped = false;

            for (const int kept : keep)
            {
                if (labels[kept] != labels[index])
                    continue;

                const cv::Vec4f& kept_box = boxes[kept];
                const float kept_area = (kept_box[2] - kept_box[0]) * (kept_box[3] - kept_box[1]);
                const float width = std::min(box[2], kept_box[2]) - std::max(box[0], kept_box[0]);
                const float height = std::min(box[3], kept_box[3]) - std::max(box[1], kept_box[1]);
                const float intersection = std::max(width, 0.0f) * std::max(height, 0.0f);

                if (intersection / (area + kept_area - intersection) > iou_threshold)
                {
                    is_overlapped = true;
                    break;
                }
            }

            if (!is_overlapped)
                keep.push_back(index);
        }

        return keep;
    }

    // Move the boxes from the model input back to the original image, where they are cut
    static std::vector<cv::Vec4f> restore_boxes(const std::vector<cv::Vec4f>& boxes, const cv::Vec4f& scale,
                                                const cv::Vec4f& offset, cv::Size original_size)
    {
        const float width = static_cast<float>(original_size.width);
        const float height = static_cast<float>(original_size.height);
        std::vector<cv::Vec4f> restored(boxes.size());

        for (size_t i = 0; i < boxes.size(); ++i)
        {
            const cv::Vec4f& box = boxes[i];
            const float x1 = std::clamp((box[0] - offset[0]) / scale[0], 0.0f, width);
            const float y1 = std::clamp((box[1] - offset[1]) / scale[1], 0.0f, height);
            const float x2 = std::clamp((box[2] - offset[2]) / scale[2], 0.0f, width);
            const float y2 = std::clamp((box[3] - offset[3]) / scale[3], 0.0f, height);
            restored[i] = cv::Vec4f(x1, y1, x2, y2);
        }

        return restored;
    }

private:
    static float sigmoid(float logit)
    {
        return 1 / (1 + std::exp(-logit));
    }

    // Indices of the scores, from the highest one
    static std::vector<int> sort_scores(const std::vector<float>& scores)
    {
        std::vector<int> order(scores.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return scores[i] > scores[j]; });
        return order;
    }

    // Boxes, scores and labels at the first indices, up to max_detections
    static Decoded select(const std::vector<cv::Vec4f>& boxes, const std::vector<float>& scores, const std::vector<int>& labels,
                          const std::vector<int>& indices, int max_detections)
    {
        const size_t count = std::min(indices.size(), static_cast<size_t>(max_detections));
        std::vector<cv::Vec4f> selected_boxes(count);
        std::vector<float> selected_scores(count);
        std::vector<int> selected_labels(count);

        for (size_t i = 0; i < count; ++i)
        {
            const int index = indices[i];
            selected_boxes[i] = boxes[index];
            selected_scores[i] = scores[index];
            selected_labels[i] = labels[index];
        }

        return {std::move(selected_boxes), std::move(selected_scores), std::move(selected_labels)};
    }
};

// Detection

// Detected object, with its box as (x1, y1, x2, y2) in pixels of the original image
struct Detection
{
    cv::Vec4f box;
    float score = 0.0f;
    int label = 0;
};

// Detect objects with an onnx file exported by MyDets, on any backend
class Detector
{
public:
    // Convert and load the model on the backend
    // score_threshold: scores of the detections must be above it, between 0 and 1 exclusive
    // dynamic_size: size of the input when it is dynamic in the onnx file, multiples of the strides
    Detector(const std::filesystem::path& onnx_path, std::unique_ptr<Backend> backend,
             float score_threshold = 0.3f, cv::Size dynamic_size = cv::Size(512, 512))
    {
        this->info = ModelInfo::read(onnx_path, dynamic_size);
        this->score_threshold = score_threshold;

        this->backend = std::move(backend);
        this->backend->build(onnx_path);
        this->backend->load();
    }

    // Detect the objects of a BGR image, from the highest score
    std::vector<Detection> detect(const cv::Mat& image)
    {
        const auto [model_input, scale, offset] = preprocess(image);
        const std::map<std::string, cv::Mat> model_outputs = backend->run(model_input);
        return postprocess(model_outputs, scale, offset, image.size());
    }

    // Convert a BGR image to the model input
    // Returns the model input, and the scale and the offset of the letterbox
    std::tuple<cv::Mat, cv::Vec4f, cv::Vec4f> preprocess(const cv::Mat& image) const
    {
        const auto [padded, scale, offset] = Preprocess::letterbox(image, info.input_size);
        return {Preprocess::to_nchw(padded), scale, offset};
    }

    // Convert the model outputs to detections on the original image
    std::vector<Detection> postprocess(const std::map<std::string, cv::Mat>& model_outputs, const cv::Vec4f& scale,
                                       const cv::Vec4f& offset, cv::Size original_size) const
    {
        const auto [decoded_boxes, scores, labels] = decode(model_outputs);
        const std::vector<cv::Vec4f> boxes = Postprocess::restore_boxes(decoded_boxes, scale, offset, original_size);
        std::vector<Detection> detections;
        detections.reserve(boxes.size());

        for (size_t i = 0; i < boxes.size(); ++i)
        {
            const cv::Vec4f& box = boxes[i];

            if (box[2] > box[0] && box[3] > box[1])
                detections.push_back({box, scores[i], labels[i]});
        }

        return detections;
    }

    // Measure the median time of each step of the detection
    // Returns the milliseconds of the preprocessing, the inference and the postprocessing
    std::tuple<double, double, double> measure(const cv::Mat& image, int warmup_runs = 5, int timed_runs = 50)
    {
        using Clock = std::chrono::steady_clock;
        using Milliseconds = std::chrono::duration<double, std::milli>;
        std::vector<double> preprocess_times;
        std::vector<double> inference_times;
        std::vector<double> postprocess_times;
        preprocess_times.reserve(timed_runs);
        inference_times.reserve(timed_runs);
        postprocess_times.reserve(timed_runs);

        for (int i = 0; i < warmup_runs + timed_runs; ++i)
        {
            const auto start = Clock::now();
            const auto [model_input, scale, offset] = preprocess(image);
            const auto preprocessed = Clock::now();
            const std::map<std::string, cv::Mat> model_outputs = backend->run(model_input);
            const auto inferred = Clock::now();
            postprocess(model_outputs, scale, offset, image.size());
            const auto postprocessed = Clock::now();

            if (i < warmup_runs)
                continue;

            preprocess_times.push_back(Milliseconds(preprocessed - start).count());
            inference_times.push_back(Milliseconds(inferred - preprocessed).count());
            postprocess_times.push_back(Milliseconds(postprocessed - inferred).count());
        }

        return {median(preprocess_times), median(inference_times), median(postprocess_times)};
    }

private:
    ModelInfo info;
    float score_threshold = 0.0f;
    std::unique_ptr<Backend> backend;

    // Decode the outputs of the head in the metadata
    Postprocess::Decoded decode(const std::map<std::string, cv::Mat>& model_outputs) const
    {
        if (info.head == "RTMDetSepNormLike")
            return Postprocess::decode_rtmdet(model_outputs, info, score_threshold);

        if (info.head == "DFINEDecoderLike")
            return Postprocess::decode_dfine(model_outputs, info, score_threshold);

        if (info.head == "MyTinyHead")
            return Postprocess::decode_mytiny(model_outputs, info, score_threshold);

        throw std::runtime_error("unknown head " + info.head);
    }

    static double median(std::vector<double> values)
    {
        std::sort(values.begin(), values.end());
        return (values[(values.size() - 1) / 2] + values[values.size() / 2]) / 2;
    }
};

// Image input and output

// Image file read and saved as a BGR image, also at non-ascii paths on Windows
class ImageFile
{
public:
    ImageFile(const std::filesystem::path& path)
    {
        this->path = path;
    }

    // Read the image as BGR
    cv::Mat read() const
    {
        std::ifstream file(path, std::ios::binary);

        if (!file)
            throw std::runtime_error("cannot open " + path.string());

        std::vector<char> bytes(std::filesystem::file_size(path));
        file.read(bytes.data(), bytes.size());
        const cv::Mat image = cv::imdecode(bytes, cv::IMREAD_COLOR);

        if (image.empty())
            throw std::runtime_error("cannot read image " + path.string());

        return image;
    }

    // Save a BGR image in the format of the file suffix
    void save(const cv::Mat& image) const
    {
        std::vector<uint8_t> bytes;
        cv::imencode(path.extension().string(), image, bytes);

        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }

private:
    std::filesystem::path path;
};

// Draw detections on images
class Drawer
{
public:
    Drawer(const std::vector<std::string>& names)
    {
        this->names = names;
    }

    // Draw the boxes with their class and score on a copy of a BGR image
    cv::Mat draw(const cv::Mat& image, const std::vector<Detection>& detections) const
    {
        cv::Mat drawn = image.clone();

        // Line and text sizes follow the image size
        const int thickness = std::max(cvRound(std::max(image.cols, image.rows) / 300.0), 1);
        const int font = cv::FONT_HERSHEY_SIMPLEX;
        const double font_scale = 0.4 * thickness;

        for (const Detection& detection : detections)
        {
            const int x1 = cvRound(detection.box[0]);
            const int y1 = cvRound(detection.box[1]);
            const int x2 = cvRound(detection.box[2]);
            const int y2 = cvRound(detection.box[3]);

            const int hue = detection.label * 180 / static_cast<int>(names.size());
            cv::Mat pixel(1, 1, CV_8UC3, cv::Scalar(hue, 200, 255));
            cv::cvtColor(pixel, pixel, cv::COLOR_HSV2BGR);
            const cv::Scalar color = pixel.at<cv::Vec3b>(0, 0);

            std::ostringstream text_stream;
            text_stream << names.at(detection.label) << ' ' << std::fixed << std::setprecision(2) << detection.score;
            const std::string text = text_stream.str();

            int baseline = 0;
            const cv::Size text_size = cv::getTextSize(text, font, font_scale, thickness, &baseline);
            const int top = std::max(y1 - text_size.height - baseline, 0);
            const int right = x1 + text_size.width;
            const int bottom = top + text_size.height;

            cv::rectangle(drawn, cv::Point(x1, y1), cv::Point(x2, y2), color, thickness);
            cv::rectangle(drawn, cv::Point(x1, top), cv::Point(right, bottom + baseline), color, cv::FILLED);
            cv::putText(drawn, text, cv::Point(x1, bottom), font, font_scale, cv::Scalar(0, 0, 0), thickness, cv::LINE_AA);
        }

        return drawn;
    }

private:
    std::vector<std::string> names;
};

}
