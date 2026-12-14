"""CTNet from Braindecode 1.2.0; use .venv-ctnet, not the runtime environment.

Zhao et al. (2024), doi:10.1038/s41598-024-71118-7.
Braindecode adaptation by Wei Zhao and Bruno Aristimunha, MIT licensed.
The installed implementation is used unchanged, preserving its attribution.
"""
import hashlib
import importlib.metadata
import inspect

BASELINES = ("ctnet",)


def build_baseline(name, n_chans, n_outputs, n_times):
    if name != "ctnet" or importlib.metadata.version("braindecode") != "1.2.0":
        raise RuntimeError("CTNet requires pinned Braindecode 1.2.0 in .venv-ctnet")
    from braindecode.models import CTNet
    options = dict(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times)
    model = CTNet(**options)
    metadata = dict(name=name, n_times=n_times, constructor=options,
                    implementation="braindecode 1.2.0", license="MIT",
                    defaults={k: repr(v.default) for k, v in inspect.signature(CTNet).parameters.items() if k not in options},
                    source_sha256=hashlib.sha256(inspect.getsource(CTNet).encode()).hexdigest(),
                    adaptations=["dataset-specific input/output dimensions; no architecture changes"],
                    temporal_policy="native sample-count kernels/pooling at each dataset rate; no scaling/resampling")
    return model, metadata
