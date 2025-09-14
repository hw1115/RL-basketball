# convert_onnx.py
import torch, onnxruntime as ort, numpy as np
from stable_baselines3 import PPO
from environment import BasketballEnv

MODEL_PATH = "final_model.zip"
ONNX_PATH = "model.onnx"

class OnnxablePolicy(torch.nn.Module):
    def __init__(self, policy): super().__init__(); self.policy = policy
    def forward(self, observation): action, _ = self.policy.predict(observation, deterministic=True); return torch.from_numpy(action)

def main():
    model = PPO.load(MODEL_PATH, device='cpu')
    onnxable_model = OnnxablePolicy(model.policy)
    env = BasketballEnv(render_mode=None)
    dummy_input = torch.randn(1, *env.observation_space.shape)
    env.close()
    torch.onnx.export(onnxable_model, dummy_input, ONNX_PATH, opset_version=12, input_names=["observation"], output_names=["action"])
    print(f"ONNX 변환 완료: {ONNX_PATH}")
    print("\n--- ONNX 모델 검증 ---")
    try:
        ort_session = ort.InferenceSession(ONNX_PATH)
        input_name, output_name = ort_session.get_inputs()[0].name, ort_session.get_outputs()[0].name
        result = ort_session.run([output_name], {input_name: dummy_input.numpy().astype(np.float32)})
        print(f"검증 성공! 입력 shape: {dummy_input.numpy().shape}, 출력 action: {result[0]}")
    except Exception as e: print(f"검증 실패: {e}")

if __name__ == '__main__': main()
