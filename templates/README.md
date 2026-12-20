# Extension templates

One folder for each kind of plugin (model, benchmark, metric, data and tool), and one for a capability, which is not a
plugin: it has no registry.
`python -m brainscore.new <kind> <identifier>` makes a plugin from a template, with your identifier in place of the
`your-...` names. Each kind and its page are in [Extend UMI](../docs/guides/extend.md#kinds-of-plugin).

## Try the templates

The folders in `templates/` are plugins. Started from the `templates/` folder, this runs as written. The score is a number near zero: the template model has random weights.

```python
import brainscore
import new_data, new_metric, new_benchmark, new_model, new_tool   # importing a template registers it

# Load each template by its identifier: model identifier, data identifier, and so on
stimuli   = brainscore.load_stimulus_set('your-stimuli')
data      = brainscore.load_dataset('your-measurements')
metric    = brainscore.load_metric('your-metric')
model     = brainscore.load_model('your-model')
benchmark = brainscore.load_benchmark('your-benchmark')
tool      = brainscore.load_tool('your-tool')
score     = brainscore.score('your-model', 'your-benchmark')
print(len(stimuli), data.shape)   # 32 (32, 16)
```
