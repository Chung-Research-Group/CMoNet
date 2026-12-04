# manuscript_numbers

**Manuscript:** Section 2.1 (reference pressure: 1,199; 98.7 / 99.8 / 98.6%; 9%), Section 3.1 (PMTransformer parameters)

Written for the release from the stored inputs. reference_pressure.py reproduces the manuscript values on the paper v1 dataset (2,611); on the stage B dataset (2,674) the count is 1,221 and the agreements 98.7 / 99.8 / 98.6%. pmt_parameter_count.py counts 86,049,729 parameters in every PMTransformer checkpoint (86.0 million; the manuscript states 86.1 million).

**Script(s):** reference_pressure.py, pmt_parameter_count.py

Inputs and outputs: see the docstring at the top of each script. Paths are resolved by `cmonet/release_paths.py`.
