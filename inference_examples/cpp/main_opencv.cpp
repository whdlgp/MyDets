#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

#include "mydets_inference.hpp"

// Run a model on the dnn module of opencv
class OpencvBackend : public mydets::Backend
{
public:
    // Convert the onnx file to the model format of opencv
    void build(const std::filesystem::path& onnx_path) override
    {
        // opencv uses the onnx format itself
        this->onnx_path = onnx_path;
    }

    // Load the model
    void load() override
    {
        net = cv::dnn::readNetFromONNX(onnx_path.string(), cv::dnn::ENGINE_AUTO);
        output_names = net.getUnconnectedOutLayersNames();
    }

    // Run the model and return its raw outputs by name
    std::map<std::string, cv::Mat> run(const cv::Mat& model_input) override
    {
        net.setInput(model_input);

        std::vector<cv::Mat> outputs;
        net.forward(outputs, output_names);
        std::map<std::string, cv::Mat> model_outputs;

        for (size_t i = 0; i < outputs.size(); ++i)
            model_outputs[output_names[i]] = outputs[i];

        return model_outputs;
    }

private:
    std::filesystem::path onnx_path;
    cv::dnn::Net net;
    std::vector<std::string> output_names;
};

struct Arguments
{
    std::filesystem::path onnx_path;
    std::filesystem::path names_path;
    std::filesystem::path image_path;
    float score = 0.3f;
    cv::Size size = cv::Size(512, 512);
};

// Read the arguments of the command line
Arguments read_arguments(int argc, char** argv)
{
    const std::string usage = "usage: main_opencv <onnx_path> <names_path> <image_path> [--score SCORE] [--size WIDTH HEIGHT]";
    const std::vector<std::string> values(argv + 1, argv + argc);
    std::vector<std::string> paths;
    Arguments arguments;

    for (size_t i = 0; i < values.size(); ++i)
    {
        if (values[i] == "--score" && i + 1 < values.size())
        {
            arguments.score = std::stof(values[i + 1]);
            i += 1;
        }
        else if (values[i] == "--size" && i + 2 < values.size())
        {
            arguments.size = cv::Size(std::stoi(values[i + 1]), std::stoi(values[i + 2]));
            i += 2;
        }
        else if (values[i].rfind("--", 0) == 0)
            throw std::invalid_argument(usage);
        else
            paths.push_back(values[i]);
    }

    if (paths.size() != 3)
        throw std::invalid_argument(usage);

    arguments.onnx_path = paths[0];
    arguments.names_path = paths[1];
    arguments.image_path = paths[2];
    return arguments;
}

// Read the class names, one per line
std::vector<std::string> read_names(const std::filesystem::path& names_path)
{
    std::ifstream file(names_path);

    if (!file)
        throw std::runtime_error("cannot open " + names_path.string());

    std::vector<std::string> names;
    std::string name;

    while (std::getline(file, name))
    {
        if (!name.empty() && name.back() == '\r')
            name.pop_back();

        names.push_back(name);
    }

    return names;
}

// Detect the objects of an image with opencv, draw them and measure the time
// Saved in the current directory as <image name>_opencv.jpg
int main(int argc, char** argv)
{
    try
    {
        const Arguments arguments = read_arguments(argc, argv);
        const std::vector<std::string> names = read_names(arguments.names_path);
        const cv::Mat image = mydets::ImageFile(arguments.image_path).read();

        // Detect
        mydets::Detector detector(arguments.onnx_path, std::make_unique<OpencvBackend>(), arguments.score, arguments.size);
        const std::vector<mydets::Detection> detections = detector.detect(image);

        // Draw
        const std::filesystem::path out_path = arguments.image_path.stem().string() + "_opencv.jpg";
        mydets::ImageFile(out_path).save(mydets::Drawer(names).draw(image, detections));
        std::cout << "Saved: " << out_path.string() << '\n';

        // Measure
        const auto [preprocess, inference, postprocess] = detector.measure(image);
        std::cout << std::fixed << std::setprecision(1);
        std::cout << "preprocess: " << preprocess << " ms\n";
        std::cout << "inference: " << inference << " ms\n";
        std::cout << "postprocess: " << postprocess << " ms\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }

    return 0;
}
