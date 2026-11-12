# ChefBot's Franka Hand driver (gripper.cpp; README.md). Built against OpenSai's FrankaPanda redis driver folder: its
# headers (SaiFrankaRedisClientLocal.h, SaiFrankaDriverConfig.h), its config (config_folder/default_config.xml: the
# robot's IP and Redis prefix) and its libfranka build. OPENSAI_DRIVER_DIR points there.
cmake_minimum_required(VERSION 3.0 FATAL_ERROR)
project(chefbot_gripper_driver)
set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")

set(OPENSAI_DRIVER_DIR "$ENV{HOME}/OpenSai/drivers/FrankaPanda/redis_driver" CACHE PATH "OpenSai's FrankaPanda redis_driver folder")
add_executable(chefbot_gripper_driver gripper.cpp)

find_package(Franka REQUIRED PATHS ${OPENSAI_DRIVER_DIR}/../libfranka/build)
set(Franka_INCLUDE_DIR ${Franka_DIR}/../include)
find_library(HIREDIS_LIBRARY hiredis)
find_package(PkgConfig REQUIRED)
pkg_check_modules(JSONCPP jsoncpp)
find_library(TINYXML_LIBRARIES tinyxml2)
find_package(Eigen3 REQUIRED)

include_directories(${OPENSAI_DRIVER_DIR} ${Franka_INCLUDE_DIR} ${EIGEN3_INCLUDE_DIR} ${JSONCPP_INCLUDE_DIRS})
link_directories(${JSONCPP_LIBRARY_DIRS})
target_link_libraries(chefbot_gripper_driver ${Franka_LIBRARIES} ${HIREDIS_LIBRARY} ${JSONCPP_LIBRARIES} ${TINYXML_LIBRARIES} -lrt -lpthread)
add_definitions(-DCONFIG_FOLDER="${OPENSAI_DRIVER_DIR}/config_folder")
