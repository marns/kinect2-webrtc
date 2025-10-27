cmake_minimum_required(VERSION 3.15)
project(kinect2shim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(FIND_FREENECT2_CONFIG "Use Freenect2 CMake config" OFF)

if(FIND_FREENECT2_CONFIG)
  # Try to use an installed freenect2 config
  find_package(freenect2 CONFIG QUIET)
endif()

if(NOT freenect2_FOUND)
  message(STATUS "freenect2 config not found; falling back to manual paths.")
  # You can point LIBFREENECT2_ROOT to your libfreenect2 build/install
  set(LIBFREENECT2_ROOT "$ENV{LIBFREENECT2_ROOT}" CACHE PATH "Root of libfreenect2 build or install")
  if(NOT LIBFREENECT2_ROOT)
    # Heuristic: parent repo path
    get_filename_component(PARENT_DIR "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
    set(LIBFREENECT2_ROOT "${PARENT_DIR}")
  endif()
  set(LIBFREENECT2_INCLUDE "${LIBFREENECT2_ROOT}/include")
  set(LIBFREENECT2_INCLUDE_GEN "${LIBFREENECT2_ROOT}/build")
  # Common build lib dir
  set(LIBFREENECT2_LIB_DIR "${LIBFREENECT2_ROOT}/build/lib")
  find_library(FREENECT2_LIB freenect2 PATHS "${LIBFREENECT2_LIB_DIR}" "${LIBFREENECT2_ROOT}/lib" NO_DEFAULT_PATH)
  if(NOT FREENECT2_LIB)
    message(FATAL_ERROR "Could not find freenect2 library. Set LIBFREENECT2_ROOT or install freenect2.")
  endif()
endif()

add_library(kinect2shim SHARED kinect2shim.cpp)

if(freenect2_FOUND)
  target_link_libraries(kinect2shim PRIVATE freenect2)
  target_include_directories(kinect2shim PRIVATE ${freenect2_INCLUDE_DIRS})
else()
  target_include_directories(kinect2shim PRIVATE ${LIBFREENECT2_INCLUDE} ${LIBFREENECT2_INCLUDE_GEN})
  target_link_libraries(kinect2shim PRIVATE ${FREENECT2_LIB})
endif()

if(APPLE)
  set_target_properties(kinect2shim PROPERTIES OUTPUT_NAME "kinect2shim" SUFFIX ".dylib")
endif()
