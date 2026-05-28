#!/bin/bash
# Quick smoke test for nanochat-CANN on NPU
# Tests: device detection, model build, forward pass, backward pass
# Should complete in < 1 minute

set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat-cann"

echo "=== Test 1: Device autodetection ==="
python3 -c "
from nanochat.common import autodetect_device_type, _detect_compute_dtype, COMPUTE_DTYPE
dt = autodetect_device_type()
print(f'Device type: {dt}')
dtype, reason = _detect_compute_dtype()
print(f'Compute dtype: {dtype} ({reason})')
assert dt == 'npu', f'Expected npu, got {dt}'
print('PASSED')
"

echo ""
echo "=== Test 2: compute_init ==="
python3 -c "
from nanochat.common import compute_init, autodetect_device_type
dt = autodetect_device_type()
ddp, rank, local_rank, world_size, device = compute_init(dt)
print(f'Device: {device}, DDP: {ddp}, World size: {world_size}')
assert device.type == 'npu'
print('PASSED')
"

echo ""
echo "=== Test 3: Model build on NPU ==="
python3 -c "
import torch
from nanochat.common import compute_init, autodetect_device_type, get_peak_flops
dt = autodetect_device_type()
ddp, rank, local_rank, world_size, device = compute_init(dt)

# Build a tiny model for testing
from nanochat.gpt import GPT, GPTConfig
config = GPTConfig(sequence_len=128, vocab_size=512, n_layer=2, n_head=4, n_kv_head=4, n_embd=256, window_pattern='L')
with torch.device('meta'):
    model = GPT(config)
model.to_empty(device=device)
model.init_weights()
print(f'Model params: {sum(p.numel() for p in model.parameters()):,}')

# Test forward pass
model.train()
x = torch.randint(0, 512, (2, 128), device=device)
y = torch.randint(0, 512, (2, 128), device=device)
loss = model(x, y)
print(f'Forward loss: {loss.item():.4f}')
print('PASSED')
"

echo ""
echo "=== Test 4: Backward pass ==="
python3 -c "
import torch
from nanochat.common import compute_init, autodetect_device_type
dt = autodetect_device_type()
ddp, rank, local_rank, world_size, device = compute_init(dt)

from nanochat.gpt import GPT, GPTConfig
config = GPTConfig(sequence_len=128, vocab_size=512, n_layer=2, n_head=4, n_kv_head=4, n_embd=256, window_pattern='L')
with torch.device('meta'):
    model = GPT(config)
model.to_empty(device=device)
model.init_weights()

optimizer = model.setup_optimizer()
x = torch.randint(0, 512, (2, 128), device=device)
y = torch.randint(0, 512, (2, 128), device=device)
loss = model(x, y)
loss.backward()
optimizer.step()
model.zero_grad()
print(f'Backward passed, loss: {loss.item():.4f}')
print('PASSED')
"

echo ""
echo "=== Test 5: Inference / generate ==="
python3 -c "
import torch
from nanochat.common import compute_init, autodetect_device_type
dt = autodetect_device_type()
ddp, rank, local_rank, world_size, device = compute_init(dt)

from nanochat.gpt import GPT, GPTConfig
config = GPTConfig(sequence_len=128, vocab_size=512, n_layer=2, n_head=4, n_kv_head=4, n_embd=256, window_pattern='L')
with torch.device('meta'):
    model = GPT(config)
model.to_empty(device=device)
model.init_weights()
model.eval()

tokens = [0, 1, 2, 3] * 4  # dummy tokens
generated = list(model.generate(tokens, max_tokens=8, temperature=0.0))
print(f'Generated {len(generated)} tokens: ...')
print('PASSED')
"

echo ""
echo "=== All tests passed! ==="
