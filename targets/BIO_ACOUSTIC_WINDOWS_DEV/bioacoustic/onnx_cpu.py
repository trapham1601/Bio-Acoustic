"""Giới hạn nhóm luồng xử lý cho phiên ONNX Runtime chỉ dùng CPU."""


def cpu_session_options(ort, threads):
    """Tắt vòng chờ bận khi nhiều mô hình dùng chung CPU ít lõi."""
    if type(threads) is not int or threads < 1:
        raise ValueError("cpu_threads phải là số nguyên dương.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return options


class CancellableOnnxModel:
    """Cấp cờ dừng ONNX Runtime riêng cho luồng nền trực tiếp."""
    _run_options = None

    def enable_cancellation(self):
        from onnxruntime import RunOptions
        self._run_options = RunOptions()

    def cancel_inference(self):
        if self._run_options is not None:
            self._run_options.terminate = True

    def _run_onnx(self, feeds):
        if self._run_options is None:
            return self.session.run(None, feeds)
        return self.session.run(None, feeds, self._run_options)
