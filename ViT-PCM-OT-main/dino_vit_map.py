#%% 

mappa = {
    'cls_token':'cls',
    'pos_embed':'Transformer/posembed_input/pos_embedding',
    'norm':
    {
        'weight':'Transformer/encoder_norm/scale',
        'bias':'Transformer/encoder_norm/bias',
    },
    'patch_embed':
    {
        'proj':
        {
            'weight':'embedding/kernel',
            'bias':'embedding/bias',
        },
    }

}
blocks = {}
for i in range(12):
    blocks[str(i)] = {
            'attn':
            {
                'proj':
                {
                    'weight':f'Transformer/encoderblock_{i}/MultiHeadDotProductAttention_1/out/kernel',
                    'bias':f'Transformer/encoderblock_{i}/MultiHeadDotProductAttention_1/out/bias',
                },
                'qkv':
                {
                    'weight':
                    {
                        'q':f'Transformer/encoderblock_{i}/MultiHeadDotProductAttention_1/query/kernel',
                        'k':f'Transformer/encoderblock_{i}/MultiHeadDotProductAttention_1/key/kernel',
                        'v':f'Transformer/encoderblock_{i}/MultiHeadDotProductAttention_1/value/kernel',
                    },
                    'bias':
                    {
                        'q':f'Transformer/encoderblock_{i}/MultiHeadDotProductAttention_1/query/bias',
                        'k':f'Transformer/encoderblock_{i}/MultiHeadDotProductAttention_1/key/bias',
                        'v':f'Transformer/encoderblock_{i}/MultiHeadDotProductAttention_1/value/bias',
                    },
                },
            },
            'mlp':
            {
                'fc1':
                {
                    'weight':f'Transformer/encoderblock_{i}/MlpBlock_3/Dense_0/kernel',
                    'bias':f'Transformer/encoderblock_{i}/MlpBlock_3/Dense_0/bias',
                },
                'fc2':
                {
                    'weight':f'Transformer/encoderblock_{i}/MlpBlock_3/Dense_1/kernel',
                    'bias':f'Transformer/encoderblock_{i}/MlpBlock_3/Dense_1/bias',
                },
            },
            'norm1':
            {
                'weight':f'Transformer/encoderblock_{i}/LayerNorm_0/scale',
                'bias':f'Transformer/encoderblock_{i}/LayerNorm_0/bias',
            },
            'norm2':
            {
                'weight':f'Transformer/encoderblock_{i}/LayerNorm_2/scale',
                'bias':f'Transformer/encoderblock_{i}/LayerNorm_2/bias',
            },
        }
mappa = {
    'blocks': blocks,
    **mappa,
    }
# %%
