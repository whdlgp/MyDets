cmake_minimum_required(VERSION 3.21)
project(mydets_inference LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV 5.1 REQUIRED COMPONENTS core dnn imgcodecs imgproc)

add_executable(main_opencv main_opencv.cpp)
target_link_libraries(main_opencv PRIVATE ${OpenCV_LIBS})

# copy the dll files next to the exe
if(WIN32)
    add_custom_command(TARGET main_opencv POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:main_opencv> $<TARGET_FILE_DIR:main_opencv>
        COMMAND_EXPAND_LISTS
    )
endif()
