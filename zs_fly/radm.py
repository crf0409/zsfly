import numpy as np
from PIL import Image

# 生成一个32x32x3的随机uint8数组，代表RGB像素
arr = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)

# 转成图片
img = Image.fromarray(arr, 'RGB')

# 保存为png格式
img.save('random_block.png')
