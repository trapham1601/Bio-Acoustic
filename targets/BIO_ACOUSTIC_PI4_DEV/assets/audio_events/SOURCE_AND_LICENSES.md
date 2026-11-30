# Thông tin nguồn và giấy phép của mô hình âm thanh môi trường

Gói này chứa bản xuất ONNX Qualcomm AI Hub Models của YAMNet v0.59.0 (`yamnet.onnx`, `yamnet.data`, `labels.txt` và `metadata.json`). Mô hình được phân phối trong kho phát hành chính thức của Qualcomm AI Hub Models; dự án xuất/đóng gói dùng giấy phép BSD-3-Clause. Phần triển khai YAMNet gốc và mô hình huấn luyện trước thuộc TensorFlow Models / Google, theo giấy phép Apache-2.0. Bộ phân loại có 521 lớp sự kiện AudioSet. AudioSet là kho dữ liệu dùng để huấn luyện; ứng dụng này không phân phối lại âm thanh AudioSet.

Nguồn:
- Qualcomm AI Hub Models YAMNet card: https://github.com/qualcomm/ai-hub-models/tree/main/src/qai_hub_models/models/yamnet
- Qualcomm model project license: https://github.com/qualcomm/ai-hub-models/blob/main/LICENSE
- Qualcomm v0.59.0 ONNX export archive: https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yamnet/releases/v0.59.0/yamnet-onnx-float.zip
- TensorFlow YAMNet implementation and license headers: https://github.com/tensorflow/models/tree/master/research/audioset/yamnet
- TensorFlow Models root license: https://github.com/tensorflow/models/blob/master/LICENSE

Thông báo giấy phép BSD-3-Clause của Qualcomm:
Copyright 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

YAMNet Apache-2.0 license text: https://www.apache.org/licenses/LICENSE-2.0
