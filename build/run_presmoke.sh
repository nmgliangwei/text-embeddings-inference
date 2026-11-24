#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
set -e

readonly CUR_DIR=$(dirname "$(readlink -f "$0")")

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

npu-smi info

pip3 install pytest pytest-cov pytest-html
rm -f $(which python-text-embeddings-server)
cd $CUR_DIR/..
cd backends/python/server && make -j$(nproc) && make install && pip3 cache purge
cd $CUR_DIR/..
python3 -m pytest tests/ -vs
