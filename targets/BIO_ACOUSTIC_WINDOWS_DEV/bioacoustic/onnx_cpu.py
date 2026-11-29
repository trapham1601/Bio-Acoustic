"""Bound the worker pool for a CPU-only ONNX Runtime session."""


def cpu_session_options(ort, threads):
    """Disable idle spinning when sharing a small CPU between models."""
    if type(threads) is not int or threads < 1:
        raise ValueError("cpu_threads must be a positive integer")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return options


class CancellableOnnxModel:
    """Give a live worker its own ONNX Runtime termination flag."""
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
