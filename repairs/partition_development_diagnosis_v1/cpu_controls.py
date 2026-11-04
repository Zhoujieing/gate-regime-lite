"""Small synthetic CPU controls; never loads pretrained weights or frozen cases."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import Qwen3Config,Qwen3ForCausalLM

def main():
    torch.set_num_threads(1)
    # Same BF16 hidden vectors and weights; only the readout arithmetic differs.
    w=torch.tensor([[32.,.125],[16.,0.]],dtype=torch.bfloat16)
    baseline=torch.tensor([1.,0.],dtype=torch.bfloat16)
    patched=torch.tensor([1.,.25],dtype=torch.bfloat16)
    def margin(x,fp32=False):
        y=F.linear(x.float(),w.float()) if fp32 else F.linear(x,w)
        return float(y[0].float()-y[1].float())
    precision={'native_head_effect':margin(patched)-margin(baseline),
        'FP32_arithmetic_on_same_BF16_inputs_and_weights_effect':margin(patched,True)-margin(baseline,True),
        'scope':'constructed_example_not_estimate_of_actual_8B_effect'}
    assert precision['native_head_effect']==0 and precision['FP32_arithmetic_on_same_BF16_inputs_and_weights_effect']==.03125
    results=[];calls=0
    for dtype in [torch.float32,torch.bfloat16]:
        with torch.random.fork_rng(devices=[]),torch.device('cpu'):
            torch.manual_seed(1701)
            cfg=Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
                num_attention_heads=2,num_key_value_heads=1,head_dim=8,max_position_embeddings=64,
                attention_dropout=0.,sliding_window=None,use_sliding_window=False)
            cfg._attn_implementation='eager'
            model=Qwen3ForCausalLM(cfg).to(dtype=dtype).eval();model.requires_grad_(False)
        assert all(p.device.type=='cpu' for p in model.parameters())
        ids={'C':torch.tensor([[1,2,3,4,5,6]]),'K':torch.tensor([[1,9,3,4,5,6]])}
        state={};first_state={};logits={};last=model.model.layers[-1]
        for label in ['C','K']:
            def capture(module,args,output):state[label]=output[0].detach().clone()
            handle=last.register_forward_hook(capture)
            def capture_first(module,args,output):first_state[label]=output[0].detach().clone()
            first_handle=model.model.layers[0].register_forward_hook(capture_first)
            try:
                with torch.inference_mode():logits[label]=model(input_ids=ids[label],attention_mask=torch.ones_like(ids[label]),use_cache=False).logits.clone()
                calls+=1
            finally:
                handle.remove();first_handle.remove()
        assert not torch.equal(state['C'][:,-1],state['K'][:,-1]),'nontrivial donor contrast required'
        errors=[]
        for recipient,donor in [('K','C'),('C','K')]:
            for alpha in [0,1]:
                def edit(module,args,output):
                    if alpha==0:return output
                    h=output[0].clone();h[:,-1]=state[donor][:,-1]
                    return (h,*output[1:])
                handle=last.register_forward_hook(edit)
                try:
                    with torch.inference_mode():out=model(input_ids=ids[recipient],attention_mask=torch.ones_like(ids[recipient]),use_cache=False).logits
                    calls+=1
                finally:handle.remove()
                expected=logits[recipient] if alpha==0 else logits[donor]
                assert torch.equal(out[:,-1],expected[:,-1]),'final residual readout transfer must be exact'
                assert torch.equal(out[:,:-1],logits[recipient][:,:-1]),'unselected positions changed'
                errors.append(float((out[:,-1].float()-expected[:,-1].float()).abs().max()))
        for recipient,donor in [('K','C'),('C','K')]:
            def full_sequence(module,args,output):return (first_state[donor].clone(),*output[1:])
            handle=model.model.layers[0].register_forward_hook(full_sequence)
            try:
                with torch.inference_mode():out=model(input_ids=ids[recipient],attention_mask=torch.ones_like(ids[recipient]),use_cache=False).logits
                calls+=1
            finally:handle.remove()
            assert torch.equal(out,logits[donor]),'whole-sequence residual must reproduce donor logits'
            def earlier_only(module,args,output):
                h=output[0].clone();h[:,1]=state[donor][:,1]
                return (h,*output[1:])
            handle=last.register_forward_hook(earlier_only)
            try:
                with torch.inference_mode():out=model(input_ids=ids[recipient],attention_mask=torch.ones_like(ids[recipient]),use_cache=False).logits
                calls+=1
            finally:handle.remove()
            assert torch.equal(out[:,-1],logits[recipient][:,-1]),'last-layer earlier position must not affect final-token readout'
        results.append({'dtype':str(dtype),'zero_and_bidirectional_final_residual_max_error':max(errors),
            'unselected_positions_unchanged':True,'nontrivial_donor_contrast':True,
            'whole_sequence_residual_donor_logits_exact':True,'last_layer_earlier_position_final_logit_null_exact':True})
    result={'status':'passed','real_model_forward_calls':0,'frozen_dataset_forward_calls':0,'GPU_forward_calls':0,
        'synthetic_random_two_layer_Qwen3_CPU_forward_calls':calls,'pretrained_weights_loaded':False,
        'precision_example':precision,'final_residual_positive_control':results,
        'interpretation':'validates diagnostic controls only; does not establish precision as cause of the development failure'}
    path=Path(__file__).resolve().parents[2]/'experiments/partition_development_diagnosis_v1/cpu_controls.json'
    path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
