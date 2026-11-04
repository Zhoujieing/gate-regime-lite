"""Nested-selection leakage controls and actual multilayer hook equivalence."""
from pathlib import Path
import sys,unittest
import numpy as np,pandas as pd,torch
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from grm.nested_layers import baseline_columns,regime_columns,fit_outer_fold,splits_for,auc_kernel
from grm.multilayer_capture import MinimalLayerCapture,aggregate
from grm.partition_cpu import make_cpu_fixture
from grm.hooks import RegimeCapture

class NestedLayerTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def test_minimal_capture_matches_original_both_native_dtypes(self):
  for dtype in [torch.float32,torch.bfloat16]:
   model,snapshots,_=make_cpu_fixture(dtype);ids=snapshots['C'].input_ids
   with torch.inference_mode(),MinimalLayerCapture(model,[0,1],2,6) as new,RegimeCapture(model,[0,1],sl=slice(2,6),check=True,save_topk=False) as old:
    model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
   for layer in [0,1]:
    expected=np.column_stack([old.out[layer][n].numpy() for n in ['rho_pp','rho_pn','rho_np','rho_nn','abs_mass']])
    self.assertTrue(np.array_equal(expected,new.out[layer]))
    values=aggregate(new.out[layer],layer)
    self.assertAlmostEqual(sum(values[f'L{layer}_{n}'] for n in ['rho_pp','rho_pn','rho_np','rho_nn']),1,places=6)
   self.assertEqual(new.handles,[])
 def fixture(self):
  rng=np.random.default_rng(17);groups=np.repeat(np.arange(30),2);y=np.tile([0,1],30);layers=[0,1]
  cols=list(dict.fromkeys(baseline_columns(layers)+sum([regime_columns(l) for l in layers],[])))
  f=pd.DataFrame({c:rng.normal(size=60) for c in cols});f['L0_rho_pp']=y+rng.normal(0,.2,60)
  return f,y,groups,layers
 def test_outer_test_labels_cannot_change_selection_or_predictions(self):
  f,y,g,layers=self.fixture();train,test=splits_for(y,g,3,1701)[0]
  first=fit_outer_fold(f,y,g,train,test,layers,0,inner_folds=2)
  altered=y.copy();altered[test]=1-altered[test]
  second=fit_outer_fold(f,altered,g,train,test,layers,0,inner_folds=2)
  self.assertEqual(first['selected_layer'],second['selected_layer'])
  self.assertEqual(first['selection_curve'],second['selection_curve'])
  for key in first['predictions']:np.testing.assert_array_equal(first['predictions'][key],second['predictions'][key])
  outer=set(g[test])
  for split in first['inner_group_splits']:
   self.assertFalse(outer.intersection(split['train_groups']));self.assertFalse(outer.intersection(split['validation_groups']))
   self.assertFalse(set(split['train_groups'])&set(split['validation_groups']))
 def test_outer_test_features_cannot_change_selection(self):
  f,y,g,layers=self.fixture();train,test=splits_for(y,g,3,1701)[0]
  a=fit_outer_fold(f,y,g,train,test,layers,0,inner_folds=2)
  f.iloc[test]=1e6
  b=fit_outer_fold(f,y,g,train,test,layers,0,inner_folds=2)
  self.assertEqual(a['selected_layer'],b['selected_layer']);self.assertEqual(a['selection_curve'],b['selection_curve'])
 def test_weighted_auc_handles_ties_like_sklearn(self):
  y=np.array([0,1,0,1,0,1]);p=np.array([.1,.1,.3,.4,.4,.9]);w=np.array([2,2,1,1,3,3])
  self.assertAlmostEqual(auc_kernel(y,p)(w),roc_auc_score(y,p,sample_weight=w),places=14)

if __name__=='__main__':unittest.main(verbosity=2)
