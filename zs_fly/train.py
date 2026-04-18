# import os
#
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# import tempfile
#
# import tensorflow as tf
# import numpy as np
# import matplotlib.pyplot as plt
# import random
# from collections import deque
#
# # === NEW: 导入真实评估函数 =========================================
# from xuan_jian import get_texture_evaluation_score
# # ===================================================================
#
# IMAGE_SIZE   = 32
# CHANNELS     = 3
# BATCH_SIZE   = 64
# TIMESTEPS    = 200
# BUFFER_SIZE  = 10_000
# REPLAY_BATCH = 64
# EPOCHS       = 100
#
#
# # ---------- 经验回放池 ------------------------------------------------
# class ReplayBuffer:
#     def __init__(self, max_size):
#         self.buffer = deque(maxlen=max_size)
#
#     def add(self, imgs):
#         self.buffer.extend(imgs)
#
#     def sample(self, n):
#         if len(self.buffer) < n:
#             return []
#         return random.sample(self.buffer, n)
#
#     def __len__(self):
#         return len(self.buffer)
#
#
#
#
# # --- 4. 扩散模型网络 (U-Net Model) ---
# def get_timestep_embedding(timesteps, embedding_dim):
#     """
#     将时间步长 t 转换为高维向量表示。
#     参数:
#         timesteps: 形状为 (batch_size,) 的张量。
#         embedding_dim: 嵌入向量的维度。
#     返回:
#         形状为 (batch_size, embedding_dim) 的嵌入向量。
#     """
#     half_dim = embedding_dim // 2
#     exponent = tf.range(half_dim, dtype=tf.float32)
#     exponent = exponent / (half_dim - 1)
#     exponent = tf.pow(10000.0, -exponent)
#
#     # 确保 timesteps 是浮点数且有正确的维度
#     timesteps_float = tf.cast(timesteps, tf.float32)[:, tf.newaxis]
#
#     # 计算 sin 和 cos 嵌入
#     embedding = timesteps_float * exponent[tf.newaxis, :]
#     embedding = tf.concat([tf.sin(embedding), tf.cos(embedding)], axis=-1)
#     return embedding
#
#
# class UNet(tf.keras.Model):
#     """
#     一个为 16x16 图像设计的简化版 U-Net 模型。
#     它预测在给定时间步长 t 时添加到图像中的噪声。
#     """
#
#     def __init__(self):
#         super().__init__()
#         time_emb_dim = 32
#
#         # --- 编码器 (下采样部分) ---
#         self.down1 = tf.keras.layers.Conv2D(32, kernel_size=3, padding='same', activation='relu')
#         self.down2 = tf.keras.layers.Conv2D(64, kernel_size=3, strides=2, padding='same',
#                                             activation='relu')  # 16x16 -> 8x8
#         self.down3 = tf.keras.layers.Conv2D(128, kernel_size=3, strides=2, padding='same',
#                                             activation='relu')  # 8x8 -> 4x4
#
#         # 时间步嵌入的投影层 (编码器)
#         self.time_proj1 = tf.keras.layers.Dense(32)
#         self.time_proj2 = tf.keras.layers.Dense(64)
#         self.time_proj3 = tf.keras.layers.Dense(128)
#
#         # --- 解码器 (上采样部分) ---
#         # Block 1: 从 4x4->8x8, 输出通道数 64 以匹配 d2
#         self.up1 = tf.keras.layers.Conv2DTranspose(64, kernel_size=3, strides=2, padding='same', activation='relu')
#
#         # Block 2: 从 8x8->16x16, 输出通道数 32 以匹配 d1
#         self.up2 = tf.keras.layers.Conv2DTranspose(32, kernel_size=3, strides=2, padding='same', activation='relu')
#
#         # 时间步嵌入的投影层 (解码器)
#         self.time_proj_up1 = tf.keras.layers.Dense(64)
#         self.time_proj_up2 = tf.keras.layers.Dense(32)
#
#         # 输出层，预测噪声
#         self.output_conv = tf.keras.layers.Conv2D(CHANNELS, kernel_size=1)
#
#     def call(self, x, t):
#         # 1. 时间步嵌入
#         t_emb = get_timestep_embedding(t, 32)
#
#         # 2. 编码器路径
#         # Block 1
#         d1 = self.down1(x)
#         d1 = d1 + self.time_proj1(t_emb)[:, None, None, :]  # Shape: (batch, 16, 16, 32)
#
#         # Block 2
#         d2 = self.down2(d1)
#         d2 = d2 + self.time_proj2(t_emb)[:, None, None, :]  # Shape: (batch, 8, 8, 64)
#
#         # Block 3 (Bottleneck)
#         bottleneck = self.down3(d2)
#         bottleneck = bottleneck + self.time_proj3(t_emb)[:, None, None, :]  # Shape: (batch, 4, 4, 128)
#
#         # 3. 解码器路径
#         # Decoder Block 1
#         u1 = self.up1(bottleneck)  # Upsample: (batch, 4, 4, 128) -> (batch, 8, 8, 64)
#         u1 = u1 + d2  # Skip connection: (8,8,64) + (8,8,64). OK.
#         u1 = u1 + self.time_proj_up1(t_emb)[:, None, None, :]
#
#         # Decoder Block 2
#         u2 = self.up2(u1)  # Upsample: (batch, 8, 8, 64) -> (batch, 16, 16, 32)
#         u2 = u2 + d1  # Skip connection: (16,16,32) + (16,16,32). OK.
#         u2 = u2 + self.time_proj_up2(t_emb)[:, None, None, :]
#
#         # 4. 输出
#         return self.output_conv(u2)
#
#
# # --- 5. DDPM 主逻辑 ---
# class DynamicDDPM:
#     def __init__(self, model, replay_buffer, timesteps=200):
#         self.model = model
#         self.replay_buffer = replay_buffer
#         self.timesteps = timesteps
#         self.optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
#         self.loss_fn = tf.keras.losses.MeanSquaredError()
#
#         # 动态扩散范围：初始 beta_end
#         self.current_beta_end = tf.Variable(0.02, dtype=tf.float32, trainable=False)
#         self.beta_start = 0.0001
#
#         # 预计算扩散过程中的各种系数
#         self._update_diffusion_schedule()
#
#     def _update_diffusion_schedule(self):
#         """根据当前的 self.current_beta_end 重新计算扩散系数"""
#         self.betas = tf.linspace(self.beta_start, self.current_beta_end, self.timesteps)
#         self.alphas = 1.0 - self.betas
#         self.alpha_bars = tf.math.cumprod(self.alphas)
#
#         # 用于前向过程（加噪）
#         self.sqrt_alpha_bars = tf.sqrt(self.alpha_bars)
#         self.sqrt_one_minus_alpha_bars = tf.sqrt(1.0 - self.alpha_bars)
#
#         # 用于反向过程（去噪）
#         self.sqrt_recip_alphas = tf.sqrt(1.0 / self.alphas)
#         self.posterior_variance = self.betas * (1. - tf.pad(self.alpha_bars[:-1], [[1, 0]], constant_values=1.0)) / (
#                     1. - self.alpha_bars)
#
#     def forward_noise(self, x0, t):
#         """前向加噪过程"""
#         noise = tf.random.normal(shape=tf.shape(x0))
#
#         # 根据时间步 t 提取对应的系数
#         sqrt_alpha_bar_t = tf.gather(self.sqrt_alpha_bars, t)[:, None, None, None]
#         sqrt_one_minus_alpha_bar_t = tf.gather(self.sqrt_one_minus_alpha_bars, t)[:, None, None, None]
#
#         # 计算加噪后的图像 xt
#         xt = sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise
#         return xt, noise
#
#     @tf.function
#     def train_step(self, images):
#         """单个训练步骤"""
#         with tf.GradientTape() as tape:
#             # 1. 随机选择时间步 t
#             t = tf.random.uniform(shape=[tf.shape(images)[0]], minval=0, maxval=self.timesteps, dtype=tf.int32)
#
#             # 2. 对图像进行加噪
#             xt, noise = self.forward_noise(images, t)
#
#             # 3. 模型预测噪声
#             predicted_noise = self.model(xt, t)
#
#             # 4. 计算损失
#             loss = self.loss_fn(noise, predicted_noise)
#
#         # 5. 计算梯度并更新模型权重
#         gradients = tape.gradient(loss, self.model.trainable_variables)
#         self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
#         return loss
#
#     def adjust_diffusion_range(self, avg_score):
#         """根据评估分数动态调整扩散范围"""
#         # 目标分数，我们希望模型能达到这个分数
#         target_score = 0.2
#         # 调整速率
#         adjustment_rate = 0.002
#
#         # 计算分数与目标的差距
#         error = avg_score - target_score
#
#         # 根据差距调整 beta_end。
#         # 如果分数低 (error > 0)，增加 beta_end，意味着更大的噪声，鼓励模型探索更多可能性。
#         # 如果分数高 (error < 0)，减小 beta_end，意味着更小的噪声，鼓励模型进行微调和优化。
#         adjustment = error * adjustment_rate  # 标准化
#         self.current_beta_end.assign_add(adjustment)
#
#         # 限制 beta_end 的范围，防止其过大或过小
#         self.current_beta_end.assign(tf.clip_by_value(self.current_beta_end, 0.005, 0.1))
#
#         # 更新扩散系数
#         self._update_diffusion_schedule()
#         print(f"  [动态调整] 平均分: {avg_score:.2f}, 新的 Beta_end: {self.current_beta_end.numpy():.4f}")
#
#     @tf.function
#     def sample(self, num_images):
#         """从纯噪声开始，通过反向过程生成图片"""
#         # 1. 从标准正态分布开始
#         xt = tf.random.normal(shape=(num_images, IMAGE_SIZE, IMAGE_SIZE, CHANNELS))
#
#         # 2. 迭代去噪
#         for t in reversed(range(self.timesteps)):
#             t_tensor = tf.constant([t] * num_images, dtype=tf.int32)
#             predicted_noise = self.model(xt, t_tensor)
#
#             # [已修正] 使用 t_tensor 从 schedule 中 gather 系数，以获得正确的 (batch_size,) 形状，而不是使用标量 t
#             alpha_t = tf.gather(self.alphas, t_tensor)
#             sqrt_recip_alpha_t = tf.gather(self.sqrt_recip_alphas, t_tensor)
#             sqrt_one_minus_alpha_bar_t = tf.gather(self.sqrt_one_minus_alpha_bars, t_tensor)
#
#             # 计算去噪后的图像均值
#             model_mean = sqrt_recip_alpha_t[:, None, None, None] * \
#                          (xt - predicted_noise * (1.0 - alpha_t[:, None, None, None]) / sqrt_one_minus_alpha_bar_t[:,
#                                                                                         None, None, None])
#
#             if t > 0:
#                 # [已修正] 使用 t_tensor gather
#                 posterior_variance_t = tf.gather(self.posterior_variance, t_tensor)
#                 noise = tf.random.normal(shape=xt.shape)
#                 xt = model_mean + tf.sqrt(posterior_variance_t)[:, None, None, None] * noise
#             else:
#                 xt = model_mean  # 最后一步没有噪声
#
#         # 将像素值裁剪到 [-1, 1]
#         return tf.clip_by_value(xt, -1.0, 1.0)
#
#
# # --- 6. 训练与生成 ---
# def plot_images(images, epoch, avg_score):
#     """可视化生成的图片"""
#     images = (images + 1.0) / 2.0  # 反归一化到 [0, 1]
#     images = tf.clip_by_value(images, 0.0, 1.0)
#
#     plt.figure(figsize=(8, 8))
#     for i in range(min(images.shape[0], 16)):
#         plt.subplot(4, 4, i + 1)
#         plt.imshow(images[i])
#         plt.axis('off')
#     plt.suptitle(f"Epoch: {epoch}, 平均得分: {avg_score:.2f}", fontsize=16)
#     plt.tight_layout()
#     plt.show()
#
#
# def batch_texture_scores(images):
#     """
#     将 [-1,1] 张量批量转换成 PNG，再用 get_texture_evaluation_score 逐张打分。
#     返回 tf.Tensor[(B,)]，dtype float32
#     """
#     scores = []
#
#     # 1. 创建自动清理的临时目录
#     with tempfile.TemporaryDirectory(prefix="texture_eval_") as tmpdir:
#         # 2. 统一把像素转换到 [0,1] 并转成 NumPy，便于保存
#         imgs_np = ((images + 1.0) / 2.0).numpy().clip(0.0, 1.0)
#
#         # 3. 逐张写入 PNG、评估、收集分数
#         for idx, img in enumerate(imgs_np):
#             img_path = os.path.join(tmpdir, f"img_{idx:03d}.png")
#             plt.imsave(img_path, img)          # 也可用 cv2.imwrite
#
#             score = get_texture_evaluation_score(img_path)
#             scores.append(score)
#
#     # 4. 转成 Tensor 返回
#     return tf.convert_to_tensor(scores, dtype=tf.float32)
# # --------------------------------------------------------------------
#
#
# # ----------------------------- 训练主循环 -----------------------------
# def main():
#     unet = UNet()
#     replay = ReplayBuffer(BUFFER_SIZE)
#     ddpm  = DynamicDDPM(unet, replay, TIMESTEPS)
#
#     # 用随机彩图当“真实数据”
#     real_ds = tf.data.Dataset.from_tensor_slices(
#         tf.random.uniform((5000, IMAGE_SIZE, IMAGE_SIZE, CHANNELS),
#                           minval=-1, maxval=1)
#     ).shuffle(1000).batch(BATCH_SIZE)
#
#     for epoch in range(1, EPOCHS + 1):
#         print(f"\n===== Epoch {epoch}/{EPOCHS} =====")
#         # ------ 训练 ------
#         tot_loss = 0.0
#         for imgs in real_ds:
#             replay_imgs = replay.sample(REPLAY_BATCH)
#             if replay_imgs:
#                 imgs = tf.concat([imgs, tf.stack(replay_imgs)], axis=0)
#                 imgs = tf.random.shuffle(imgs)
#             loss = ddpm.train_step(imgs)
#             tot_loss += loss
#         print(f"[Train] avg loss: {tot_loss / len(real_ds):.4f}")
#
#         # ------ 生成 ------
#         gen_imgs = ddpm.sample(BATCH_SIZE)
#
#         # ------ 评估 ------
#         print("[Eval] scoring textures …")
#         scores = batch_texture_scores(gen_imgs)         # NEW
#         avg_score = tf.reduce_mean(scores).numpy()
#         print(f"[Eval] average score: {avg_score:.2f}")
#
#         # ------ 经验回放 ------
#         good = [img for img, s in zip(gen_imgs, scores) if s < avg_score]
#
#         if good:
#             replay.add(good)
#             print(f"[Replay] added {len(good)} good samples.")
#
#         # ------ 动态 β 调整 ------
#         ddpm.adjust_diffusion_range(avg_score)
#
#         # ------ 可视化 ------
#         if epoch % 5 == 0 or epoch == EPOCHS:
#             vis = ((gen_imgs + 1.0) / 2.0).numpy()
#             fig, ax = plt.subplots(4, 4, figsize=(8, 8))
#             for i, a in enumerate(ax.flatten()):
#                 a.imshow(vis[i])
#                 a.axis('off')
#             fig.suptitle(f"Ep{epoch}  avg={avg_score:.2f}")
#             plt.tight_layout()
#             plt.show()
#
#     print("Training finished.")
#
#
# if __name__ == "__main__":
#     main()

# -*- coding: utf-8 -*-
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import tempfile
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import random
from collections import deque

# === NEW: 导入真实评估函数 =========================================
from xuan_jian import get_texture_evaluation_score
# ===================================================================

IMAGE_SIZE   = 32
CHANNELS     = 3
BATCH_SIZE   = 64
TIMESTEPS    = 200
BUFFER_SIZE  = 10_000
REPLAY_BATCH = 64
EPOCHS       = 100

# ---------- 经验回放池 ------------------------------------------------
class ReplayBuffer:
    def __init__(self, max_size):
        self.buffer = deque(maxlen=max_size)

    def add(self, imgs):
        self.buffer.extend(imgs)

    def sample(self, n):
        if len(self.buffer) < n:
            return []
        return random.sample(self.buffer, n)

    def __len__(self):
        return len(self.buffer)

# --- 4. 扩散模型网络 (U-Net Model) ---
def get_timestep_embedding(timesteps, embedding_dim):
    half_dim = embedding_dim // 2
    exponent = tf.range(half_dim, dtype=tf.float32) / (half_dim - 1)
    exponent = tf.pow(10000.0, -exponent)
    timesteps_float = tf.cast(timesteps, tf.float32)[:, tf.newaxis]
    embedding = timesteps_float * exponent[tf.newaxis, :]
    return tf.concat([tf.sin(embedding), tf.cos(embedding)], axis=-1)

class UNet(tf.keras.Model):
    def __init__(self):
        super().__init__()
        # 编码器
        self.down1 = tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu')
        self.down2 = tf.keras.layers.Conv2D(64, 3, strides=2, padding='same', activation='relu')
        self.down3 = tf.keras.layers.Conv2D(128, 3, strides=2, padding='same', activation='relu')
        # 时间投影
        self.time_proj1 = tf.keras.layers.Dense(32)
        self.time_proj2 = tf.keras.layers.Dense(64)
        self.time_proj3 = tf.keras.layers.Dense(128)
        # 解码器
        self.up1 = tf.keras.layers.Conv2DTranspose(64, 3, strides=2, padding='same', activation='relu')
        self.up2 = tf.keras.layers.Conv2DTranspose(32, 3, strides=2, padding='same', activation='relu')
        self.time_proj_up1 = tf.keras.layers.Dense(64)
        self.time_proj_up2 = tf.keras.layers.Dense(32)
        self.output_conv = tf.keras.layers.Conv2D(CHANNELS, 1)

    def call(self, x, t):
        t_emb = get_timestep_embedding(t, 32)
        # 编码
        d1 = self.down1(x) + self.time_proj1(t_emb)[:, None, None, :]
        d2 = self.down2(d1) + self.time_proj2(t_emb)[:, None, None, :]
        bottleneck = self.down3(d2) + self.time_proj3(t_emb)[:, None, None, :]
        # 解码
        u1 = self.up1(bottleneck) + d2 + self.time_proj_up1(t_emb)[:, None, None, :]
        u2 = self.up2(u1) + d1 + self.time_proj_up2(t_emb)[:, None, None, :]
        return self.output_conv(u2)

# --- 5. DDPM 主逻辑 ---
class DynamicDDPM:
    def __init__(self, model, replay_buffer, timesteps=200):
        self.model = model
        self.replay_buffer = replay_buffer
        self.timesteps = timesteps
        self.optimizer = tf.keras.optimizers.Adam(1e-4)
        self.loss_fn = tf.keras.losses.MeanSquaredError()
        self.current_beta_end = tf.Variable(0.02, dtype=tf.float32, trainable=False)
        self.beta_start = 0.0001
        self._update_diffusion_schedule()

    def _update_diffusion_schedule(self):
        self.betas = tf.linspace(self.beta_start, self.current_beta_end, self.timesteps)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = tf.math.cumprod(self.alphas)
        self.sqrt_alpha_bars = tf.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = tf.sqrt(1.0 - self.alpha_bars)
        self.sqrt_recip_alphas = tf.sqrt(1.0 / self.alphas)
        self.posterior_variance = (
            self.betas * (1. - tf.pad(self.alpha_bars[:-1], [[1, 0]], constant_values=1.0)) /
            (1. - self.alpha_bars)
        )

    def forward_noise(self, x0, t):
        noise = tf.random.normal(tf.shape(x0))
        sqrt_ab = tf.gather(self.sqrt_alpha_bars, t)[:, None, None, None]
        sqrt_omb = tf.gather(self.sqrt_one_minus_alpha_bars, t)[:, None, None, None]
        return sqrt_ab * x0 + sqrt_omb * noise, noise

    @tf.function
    def train_step(self, images):
        with tf.GradientTape() as tape:
            t = tf.random.uniform([tf.shape(images)[0]], 0, self.timesteps, dtype=tf.int32)
            xt, noise = self.forward_noise(images, t)
            pred = self.model(xt, t)
            loss = self.loss_fn(noise, pred)
        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        return loss

    def adjust_diffusion_range(self, avg_score):
        target_score = 0.01
        rate = 0.002
        error = avg_score - target_score
        self.current_beta_end.assign_add(error * rate)
        self.current_beta_end.assign(tf.clip_by_value(self.current_beta_end, 0.005, 0.1))
        self._update_diffusion_schedule()
        print(f"  [动态调整] 平均分: {avg_score:.2f}, 新 Beta_end: {self.current_beta_end.numpy():.4f}")

    @tf.function
    def sample(self, num_images):
        xt = tf.random.normal((num_images, IMAGE_SIZE, IMAGE_SIZE, CHANNELS))
        for t in reversed(range(self.timesteps)):
            t_tensor = tf.constant([t] * num_images, tf.int32)
            pred_noise = self.model(xt, t_tensor)
            alpha_t = tf.gather(self.alphas, t_tensor)
            recip = tf.gather(self.sqrt_recip_alphas, t_tensor)
            omb = tf.gather(self.sqrt_one_minus_alpha_bars, t_tensor)
            mean = recip[:, None, None, None] * (xt - pred_noise * (1.0 - alpha_t[:, None, None, None]) / omb[:, None, None, None])
            if t > 0:
                var = tf.gather(self.posterior_variance, t_tensor)
                xt = mean + tf.sqrt(var)[:, None, None, None] * tf.random.normal(tf.shape(xt))
            else:
                xt = mean
        return tf.clip_by_value(xt, -1.0, 1.0)

# --- 6. 训练与生成 ---
def batch_texture_scores(images):
    scores = []
    with tempfile.TemporaryDirectory(prefix="texture_eval_") as tmpdir:
        imgs_np = ((images + 1.0) / 2.0).numpy().clip(0.0, 1.0)
        for idx, img in enumerate(imgs_np):
            img_path = os.path.join(tmpdir, f"img_{idx:03d}.png")
            plt.imsave(img_path, img)
            scores.append(get_texture_evaluation_score(img_path))
    return tf.convert_to_tensor(scores, tf.float32)

def main():
    unet = UNet()
    replay = ReplayBuffer(BUFFER_SIZE)
    ddpm  = DynamicDDPM(unet, replay, TIMESTEPS)

    real_ds = (
        tf.data.Dataset
        .from_tensor_slices(tf.random.uniform((5000, IMAGE_SIZE, IMAGE_SIZE, CHANNELS), -1, 1))
        .shuffle(1000)
        .batch(BATCH_SIZE)
    )

    for epoch in range(1, EPOCHS + 1):
        print(f"\n===== Epoch {epoch}/{EPOCHS} =====")
        # 训练
        tot_loss = 0.0
        for imgs in real_ds:
            replay_imgs = replay.sample(REPLAY_BATCH)
            if replay_imgs:
                imgs = tf.concat([imgs, tf.stack(replay_imgs)], 0)
                imgs = tf.random.shuffle(imgs)
            tot_loss += ddpm.train_step(imgs)
        print(f"[Train] avg loss: {tot_loss / len(real_ds):.4f}")

        # 生成
        gen_imgs = ddpm.sample(BATCH_SIZE)
        # —— 如果你的模型同时生成了 masks，请在这里拿到它，比如：
        # gen_masks = your_mask_generator(gen_imgs)  # 形状 (B,H,W) 或 (B,H,W,1)

        # 评估
        print("[Eval] scoring textures …")
        scores = batch_texture_scores(gen_imgs)
        avg_score = tf.reduce_mean(scores).numpy()
        print(f"[Eval] average score: {avg_score:.2f}")

        # 回放
        good = [img for img, s in zip(gen_imgs, scores) if s < avg_score]
        if good:
            replay.add(good)
            print(f"[Replay] added {len(good)} good samples.")

        # 动态 β 调整
        ddpm.adjust_diffusion_range(avg_score)

        # 可视化 & 保存
        if epoch % 2 == 0 or epoch == EPOCHS:
            vis = ((gen_imgs + 1.0) / 2.0).numpy()
            # —— 同理，如果有 gen_masks，则执行：
            # masks = gen_masks.numpy() if isinstance(gen_masks, tf.Tensor) else gen_masks
            # masks = masks[...,0] if masks.ndim == 4 else masks
            # masks = (masks * 255).astype('uint8')

            save_dir = os.path.join("saved", f"epoch_{epoch}")
            os.makedirs(os.path.join(save_dir, "images"), exist_ok=True)
            os.makedirs(os.path.join(save_dir, "masks"), exist_ok=True)

            # 保存图像
            for i, img in enumerate(vis):
                tf.keras.preprocessing.image.save_img(
                    os.path.join(save_dir, "images", f"{i:03d}.png"),
                    img,
                    scale=False
                )

            # 保存 mask（取消下面注释并替换 masks 变量即可）
            # for i, m in enumerate(masks):
            #     tf.keras.preprocessing.image.save_img(
            #         os.path.join(save_dir, "masks", f"{i:03d}.png"),
            #         m,
            #         scale=False,
            #         data_format='hw'
            #     )

            # 同时也可以直接展示
            fig, axes = plt.subplots(4, 4, figsize=(8, 8))
            for ax, img in zip(axes.flatten(), vis):
                ax.imshow(img)
                ax.axis('off')
            fig.suptitle(f"Ep{epoch}  avg={avg_score:.2f}")
            plt.tight_layout()
            plt.show()

    print("Training finished.")

if __name__ == "__main__":
    main()
