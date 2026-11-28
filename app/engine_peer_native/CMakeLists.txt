cmake_minimum_required(VERSION 3.25)
project(CyToolsEnginePeer LANGUAGES CXX)
find_package(CyEIP CONFIG REQUIRED)
add_library(cytools_engine_peer SHARED peer.cpp)
target_compile_features(cytools_engine_peer PRIVATE cxx_std_20)
target_include_directories(cytools_engine_peer SYSTEM PRIVATE "${JSON_INCLUDE}")
target_link_libraries(cytools_engine_peer PRIVATE CyEIP::Host CyEIP::Peer)
if(MSVC)
  target_compile_options(cytools_engine_peer PRIVATE /utf-8 /permissive- /bigobj)
endif()


