VERIFY = ('fi_cutlass_base', 'b12x_moe_csf', 'b12x_moe_uncomp', 'b12x_mxfp8', 'vllm_cutlass_moe', 'b12x_both_best')

MOE = ('b12x_moe_csf', 'b12x_moe_uncomp', 'vllm_cutlass_moe')

def kernel_options(name, combined_moe='b12x_moe_csf'):
    if name not in VERIFY:
        raise ValueError(name)
    moe = combined_moe if name == 'b12x_both_best' else name
    config = {}
    if moe == 'b12x_moe_uncomp':
        config['b12x_moe_uncompressed_scales'] = True
    if name in ('b12x_mxfp8', 'b12x_both_best'):
        config['linear_backend_per_quant'] = {'mxfp8': 'b12x'}
    return dict(moe_backend='b12x' if moe.startswith('b12x_moe') else 'cutlass' if moe == 'vllm_cutlass_moe' else 'flashinfer_cutlass', kernel_config=config)
