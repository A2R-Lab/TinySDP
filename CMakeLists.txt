cmake_minimum_required(VERSION 3.15)

project(TinySDP VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 CONFIG QUIET)
if(NOT Eigen3_FOUND)
    find_path(EIGEN3_INCLUDE_DIR
        NAMES Eigen/Dense
        PATHS /opt/homebrew/include/eigen3 /usr/local/include/eigen3 /usr/include/eigen3
    )
    if(NOT EIGEN3_INCLUDE_DIR)
        message(FATAL_ERROR "Eigen3 not found. Install Eigen or set EIGEN3_INCLUDE_DIR.")
    endif()
endif()

add_library(solver STATIC
    src/solver/admm.cpp
    src/solver/tiny_api.cpp
)

target_include_directories(solver
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

if(Eigen3_FOUND)
    target_link_libraries(solver PUBLIC Eigen3::Eigen)
else()
    target_include_directories(solver PUBLIC ${EIGEN3_INCLUDE_DIR})
endif()

target_compile_features(solver PUBLIC cxx_std_17)

# TinySDP-CT: continuous-time certified planning (separate from the discrete
# MPC solver above; neither depends on the other's sources).
option(TINYSDP_BUILD_CT "Build the TinySDP-CT continuous-time module" ON)
if(TINYSDP_BUILD_CT)
    # Embedded planner, checker and execution layer: header-only, no Eigen, no heap.
    add_library(tinysdp_ct_embedded INTERFACE)
    target_include_directories(tinysdp_ct_embedded INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    )
    target_compile_features(tinysdp_ct_embedded INTERFACE cxx_std_17)

    # Desktop reference: general Bernstein/SOS formulation, ADMM/IPM engine,
    # rigorous certificate. Uses Eigen and the heap.
    add_library(tinysdp_ct STATIC
        src/continuous/affine_sdp.cpp
        src/continuous/bernstein.cpp
        src/continuous/certification.cpp
        src/continuous/chain_problem.cpp
        src/continuous/polynomial_problem.cpp
        src/continuous/reduced_chain.cpp
        src/continuous/sos.cpp
    )
    target_include_directories(tinysdp_ct PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    )
    if(Eigen3_FOUND)
        target_link_libraries(tinysdp_ct PUBLIC Eigen3::Eigen)
    else()
        target_include_directories(tinysdp_ct PUBLIC ${EIGEN3_INCLUDE_DIR})
    endif()
    target_link_libraries(tinysdp_ct PUBLIC tinysdp_ct_embedded)
    target_compile_features(tinysdp_ct PUBLIC cxx_std_17)
endif()

add_subdirectory(examples)

include(CTest)
if(BUILD_TESTING AND TINYSDP_BUILD_CT)
    foreach(name
            affine_sdp arrow_ipm arrow_ldlt certified_margin continuous_math embedded_planner
            fixed_execution fixed_trajectory moving_sphere polynomial_problem reusable_ldlt)
        add_executable(${name}_test tests/${name}_test.cpp)
        target_link_libraries(${name}_test PRIVATE tinysdp_ct)
        add_test(NAME ${name} COMMAND ${name}_test)
    endforeach()
    add_test(NAME ct_closed_loop COMMAND ct_closed_loop_demo)
    set_tests_properties(ct_closed_loop PROPERTIES ENVIRONMENT "TINYSDP_OUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/ct_outputs")
endif()
