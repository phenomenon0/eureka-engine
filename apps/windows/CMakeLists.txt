cmake_minimum_required(VERSION 3.20)
project(EurekaTray LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(Eureka WIN32
    src/main.cpp
)

target_compile_definitions(Eureka PRIVATE UNICODE _UNICODE WIN32_LEAN_AND_MEAN NOMINMAX)
target_link_libraries(Eureka PRIVATE shell32 user32 advapi32 winhttp)
