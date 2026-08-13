# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest

from nemo.core.utils.cuda_python_utils import check_cuda_python_cuda_graphs_conditional_nodes_supported


class TestCheckCudaGraphsConditionalNodesSupported:
    @pytest.mark.unit
    def test_raises_environment_error_without_cuda(self, monkeypatch):
        monkeypatch.setattr("torch.cuda.is_available", lambda: False)

        with pytest.raises(EnvironmentError):
            check_cuda_python_cuda_graphs_conditional_nodes_supported()

    @pytest.mark.unit
    def test_raises_environment_error_on_rocm(self, monkeypatch):
        """On a ROCm/HIP build ``torch.cuda.is_available()`` is True, but cuda-python is
        meaningless there — it would try to dlopen libcuda.so.1 and raise a bare
        RuntimeError, which callers such as ``maybe_enable_cuda_graphs`` do not catch.
        The check has to report the unsupported environment the way callers expect.
        """
        monkeypatch.setattr("torch.cuda.is_available", lambda: True)
        monkeypatch.setattr("torch.version.hip", "7.13.99004-3309c6114a")

        with pytest.raises(EnvironmentError):
            check_cuda_python_cuda_graphs_conditional_nodes_supported()
