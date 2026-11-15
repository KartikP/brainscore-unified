from brainscore import metric_registry
from .metric import MajorityAgreement

metric_registry['majority-agreement'] = lambda **params: MajorityAgreement(**params)
