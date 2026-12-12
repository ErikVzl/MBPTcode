"""One module per low-level method of the downfolding, registered here under
the method's name. Each module has `run(mf, **opts)`, which returns the
low-level result (attributes `method` and `mf`), `downfold(low,
active_space, **opts)`, which returns its `DownfoldingTerms`, and
`coupling_self_energy(low, active_space)`, the `CouplingSelfEnergy` of the
dressed coupling (hybridization.py; refused by a method without one); the
driver reaches them only through `LOW_LEVEL`."""
from . import hf, rpa

LOW_LEVEL = {'hf': hf, 'rpa': rpa}
