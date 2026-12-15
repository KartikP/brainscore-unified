# Extension templates

One folder for each extension seam: model, benchmark, metric, data, tool and capability. Each is a
runnable skeleton with `TODO` markers, a `README.md` that lists its steps, and tests that define
the contract.

`python -m brainscore.new <kind> <identifier>` makes a plugin from a template, with your identifier in
place of the `your-...` names. The table of the seams and how to register a plugin are in
[EXTENDING.md](../EXTENDING.md#extension-seams).
