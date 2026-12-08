if(NOT TARGET tvm_runtime)
  message(FATAL_ERROR "vtar.cmake must be included at the end of TVM's CMakeLists.txt, see its header")
endif()

set(VTAR_DIR ${CMAKE_CURRENT_LIST_DIR})

if(NOT VTA_HW_PATH)
  set(VTA_HW_PATH $ENV{VTA_HW_PATH})
endif()
if(NOT EXISTS ${VTA_HW_PATH})
  message(FATAL_ERROR "VTA path '${VTA_HW_PATH}' does not exist, set VTA_HW_PATH")
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(VTA_CONFIG ${Python3_EXECUTABLE} ${VTA_HW_PATH}/config/vta_config.py)
if(EXISTS ${CMAKE_BINARY_DIR}/vta_config.json)
  message(STATUS "Use VTA config " ${CMAKE_BINARY_DIR}/vta_config.json)
  list(APPEND VTA_CONFIG --use-cfg=${CMAKE_BINARY_DIR}/vta_config.json)
endif()
execute_process(COMMAND ${VTA_CONFIG} --target OUTPUT_VARIABLE VTA_TARGET
  OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND ${VTA_CONFIG} --defs OUTPUT_VARIABLE __vta_defs
  COMMAND_ERROR_IS_FATAL ANY)
string(REGEX MATCHALL "(^| )-D[A-Za-z0-9_=.]*" VTA_DEFINITIONS "${__vta_defs}")
message(STATUS "VTA_HW_PATH=${VTA_HW_PATH} target=${VTA_TARGET}")

set(VTAR_RUNTIME_SRCS
  ${VTAR_DIR}/runtime/device_api.cc
  ${VTAR_DIR}/runtime/runtime.cc
)

# tvm_lib is tvm on the host (the simulated VTA is used from Python, that
# loads tvm) and tvm_runtime on the board (the RPC server only has it).
function(vtar_runtime_library name tvm_lib)
  add_library(${name} SHARED ${ARGN})
  target_include_directories(${name} PRIVATE
    ${VTA_HW_PATH}/include
    ${VTAR_DIR}/runtime
    # Private headers of the TVM runtime (src/runtime/workspace_pool.h).
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/3rdparty/dmlc-core/include
  )
  target_compile_definitions(${name} PRIVATE VTA_EXPORTS)
  foreach(__def ${VTA_DEFINITIONS})
    string(SUBSTRING ${__def} 3 -1 __strip_def)
    target_compile_definitions(${name} PRIVATE ${__strip_def})
  endforeach()
  # tvm and tvm_runtime bring tvm_ffi, its headers and the logging definition.
  target_link_libraries(${name} PRIVATE ${tvm_lib})
  # Next to the TVM libraries (vta_fsim is found on the PATH and linked by
  # the exported fsim modules).
  install(TARGETS ${name} RUNTIME DESTINATION lib LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)
endfunction()

if(USE_VTA_FSIM)
  vtar_runtime_library(vta_fsim tvm
    ${VTAR_RUNTIME_SRCS}
    ${VTA_HW_PATH}/src/sim/sim_driver.cc
    ${VTA_HW_PATH}/src/sim/sim_tlpp.cc
    ${VTA_HW_PATH}/src/vmem/virtual_memory.cc
  )
  # Models the dependency token queues between the modules (latency hiding).
  target_compile_definitions(vta_fsim PRIVATE USE_FSIM_TLPP)
endif()

if(USE_VTA_FPGA)
  if(VTA_TARGET STREQUAL "pynq" OR VTA_TARGET STREQUAL "ultra96" OR VTA_TARGET STREQUAL "zcu104")
    vtar_runtime_library(vta tvm_runtime ${VTAR_RUNTIME_SRCS} ${VTA_HW_PATH}/src/pynq/pynq_driver.cc)
    find_library(__cma_lib NAMES cma PATHS /usr/lib REQUIRED)
    target_link_libraries(vta PRIVATE ${__cma_lib})
  else()
    message(FATAL_ERROR "Unsupported VTA FPGA target ${VTA_TARGET}")
  endif()
endif()

if(NOT USE_VTA_FSIM AND NOT USE_VTA_FPGA)
  message(FATAL_ERROR "Set USE_VTA_FSIM=ON or USE_VTA_FPGA=ON")
endif()
