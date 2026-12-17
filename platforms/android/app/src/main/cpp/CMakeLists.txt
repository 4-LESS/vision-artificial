cmake_minimum_required(VERSION 3.18)
project(robot_vision_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

set(ONNXRUNTIME_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include")
set(ONNXRUNTIME_LIB "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/lib/${ANDROID_ABI}/libonnxruntime.so")

set(CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../core")
add_subdirectory("${CORE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/core_build")

add_library(robot_vision_jni SHARED
    jni_bridge.cpp
)

target_link_libraries(robot_vision_jni
    robot_vision_core
    ${ONNXRUNTIME_LIB}
    ${OpenCV_LIBS}
    android
    log
)
