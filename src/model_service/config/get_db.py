import os

from src.model_factory.loader.data_split import Vocab
from src.model_factory.preprocessing.text_preprocessor import TextPreprocessor
from src.model_service.config.database import async_engine, AsyncSessionLocal, SyncSessionLocal, Base
from src.model_service.dao.tb_vista_model_task_dao import TbVistaModelTaskDao
from src.model_service.service.model_task_service import add_processing, read_json_file
from src.model_service.utils.log_util import logger


async def get_db():
    """
    每一个请求处理完毕后会关闭当前连接，不同的请求使用不同的连接

    :return:
    """
    async with AsyncSessionLocal() as current_db:
        try:
            yield current_db
        finally:
            await current_db.close()

def get_sync_db():
    """获取数据库会话"""
    db = SyncSessionLocal()
    try:
        yield db
    finally:
        db.close()  # 关闭会话


async def init_create_table():
    """
    应用启动时初始化数据库连接

    :return:
    """
    logger.info('初始化数据库连接...')
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    logger.info('数据库连接成功')





async def load_all_model():
    """加载所有文本处理器根据tokenizer.json"""

    async with AsyncSessionLocal() as query_db:
        try:
            logger.info('开始加载文本处理器...')
            # 模型任务
            model_paths = await (TbVistaModelTaskDao.get_model_paths(db=query_db))
            for model_path in model_paths:
                # 获取分词配置
                tokenizer_json = read_json_file(os.path.join(model_path.model_path, "tokenizer.json"))
                if tokenizer_json:
                    # 定义文本预处理器
                    text_preprocessor = TextPreprocessor(
                        text_col="content", max_vocab=30000, min_freq=2, maxlen=120, n_cpus=1
                    )
                    # 设置分词集
                    vocab: Vocab = Vocab(
                        max_vocab=3000,
                        min_freq=2,
                        pad_idx=1,
                    )
                    vocab.set_stoi(tokenizer_json['vocab'])
                    # 设置词属性
                    text_preprocessor.vocab = vocab
                    # 添加到对象映射
                    add_processing(task_id=model_path.id, textPreprocessor=text_preprocessor)
            logger.info('文本处理器加载完成...')
        except Exception as e:
            await query_db.rollback()
            raise e
        finally:
            await query_db.close()