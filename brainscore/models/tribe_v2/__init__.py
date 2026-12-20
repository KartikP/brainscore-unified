from brainscore import model_registry
from .model import tribe_v2, tribe_v2_fitted

model_registry['tribe-v2'] = tribe_v2
model_registry['tribe-v2-fitted'] = tribe_v2_fitted
