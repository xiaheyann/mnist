# fairseq_mnist/__init__.py

# 导入子模块以触发 register_task / register_model / register_criterion 装饰器
from .tasks import mnist_task
from .models import mnist_cnn
from .criterions import mnist_ce
