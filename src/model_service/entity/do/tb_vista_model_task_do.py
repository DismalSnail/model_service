
from datetime import datetime
from sqlalchemy import Column, DateTime, Integer, String
from src.model_service.config.database import Base


class TbVistaModelTaskDo(Base):
    """
    模型任务表
    """

    __tablename__ = 'tb_vista_model_task'

    id = Column(Integer, primary_key=True, comment='参数主键')
    model_type = Column(String(1), nullable=True, default='', comment='显示类型（0 wide&deep、 1 deepFM、 2 XDeepFM）')
    model_name = Column(String(200), nullable=True, default='', comment='模型名称')
    task_name = Column(String(500), nullable=True, default='', comment='任务名称')
    model_status = Column(String(1), nullable=True, default='N', comment='-1 未启动 0 运行中 1 已完成 2 启动失败')
    model_processing = Column(String(100), nullable=True,comment='模型进度')
    model_param = Column(String(500), nullable=True, comment='模型参数')
    model_path = Column(String(500), nullable=True, comment='模型存放路径')
    gpu_core = Column(Integer, comment='GPU核心数')
    start_time = Column(DateTime, nullable=True, comment='训练开始时间')
    end_time = Column(DateTime, nullable=True, comment='训练结束时间')
    create_by = Column(String(64), nullable=True, default='', comment='创建者')
    create_time = Column(DateTime, nullable=True, default=datetime.now(), comment='创建时间')
    update_by = Column(String(64), nullable=True, default='', comment='更新者')
    update_time = Column(DateTime, nullable=True, default=datetime.now(), comment='更新时间')
