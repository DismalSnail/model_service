
from datetime import datetime
from sqlalchemy import Column, DateTime, Integer, String
from src.model_service.config.database import Base


class TbVistaTrainDataDo(Base):
    """
    训练数据表
    """

    __tablename__ = 'tb_vista_train_data'

    id = Column(Integer, primary_key=True, comment='参数主键')
    data_id = Column(Integer, nullable=True, default='', comment='数据集ID')
    content = Column(String(2000), nullable=True, default='', comment='内容')
    label_code = Column(Integer, nullable=True, default='', comment='标注结果标签值')
    label_name = Column(String(500), nullable=True, default='N', comment='标注结果标签名称')
    is_train = Column(String(1), nullable=True,comment='是否已训练')
    create_time = Column(DateTime, nullable=True, default=datetime.now(), comment='创建时间')
    update_time = Column(DateTime, nullable=True, default=datetime.now(), comment='更新时间')
