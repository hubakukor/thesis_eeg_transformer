"""Braindecode baselines with native temporal settings and raw logits."""
import importlib.metadata
import inspect
import hashlib

BASELINES = ("eegconformer", "shallowfbcspnet")


def build_baseline(name, n_chans, n_outputs, n_times):
    from braindecode.models import EEGConformer, ShallowFBCSPNet
    version = importlib.metadata.version("braindecode")
    if version != "0.8.1":
        raise RuntimeError(f"Expected Braindecode 0.8.1, found {version}")
    cls = {"eegconformer": EEGConformer, "shallowfbcspnet": ShallowFBCSPNet}[name]
    options = dict(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, add_log_softmax=False)
    options["final_fc_length" if name == "eegconformer" else "final_conv_length"] = "auto"
    model = cls(**options)
    defaults = {k: repr(v.default) for k, v in inspect.signature(cls).parameters.items() if k not in options}
    metadata = dict(name=name, n_times=n_times, implementation=f"braindecode {version}",
                    constructor=options, native_defaults=defaults,
                    source_sha256=hashlib.sha256(inspect.getsource(cls).encode()).hexdigest(),
                    adaptations=["automatic classifier dimensions", "raw logits for cross-entropy"],
                    temporal_policy="native sample-count kernels and pooling; no scaling at 500 Hz")
    return model, metadata
