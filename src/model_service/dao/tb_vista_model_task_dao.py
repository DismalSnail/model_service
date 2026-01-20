
from datetime import datetime, time
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import session

from src.model_service.entity.do.tb_vista_model_task_do import TbVistaModelTaskDo
from src.model_service.entity.vo.tb_vista_model_task_vo import VistaModelTaskPageQueryModel, TbVistaModelTaskModel
from src.model_service.exceptions.exception import ServiceException
from src.model_service.utils.page_util import PageUtil
from src.model_service.utils.snowflake_util import SnowflakeGenerator


class TbVistaModelTaskDao:
    """
    模型任务数据库操作层
    """

    @classmethod
    async def get_model_task_by_id(cls, db: AsyncSession, id: int):
        """
        根据参数配置id获取参数配置详细信息

        :param db: orm对象
        :param id: 参数配置id
        :return: 参数配置信息对象
        """
        model_task = (await db.execute(select(TbVistaModelTaskDo).where(TbVistaModelTaskDo.id == id))).scalars().first()

        return model_task

    @classmethod
    async def get_task_processing(cls, db: AsyncSession, id: int):
        """
        根据参数配置id获取参数配置详细信息

        :param db: orm对象
        :param id: 任务id
        :return: 参数配置信息对象
        """
        model_processing = (await db.execute(select(TbVistaModelTaskDo.model_processing).where(TbVistaModelTaskDo.id == id))).scalars().first()

        return model_processing

    @classmethod
    async def update_model_task_status(cls,
                                       db: AsyncSession,
                                       task_id: int = None,
                                       running_status: int = None,
                                       start_time:str = None,
                                       end_time:str = None,
                                       model_name = None,
                                       model_path = None,
                                       processing_num:int = None):
        """
        根据参数配置id获取参数配置详细信息

        :param db: orm对象
        :param task_id: 任务id
        :param running_status: 运行状态
        :return: 参数配置信息对象
        """
        if processing_num:
            return await db.execute(update(TbVistaModelTaskDo).where(TbVistaModelTaskDo.id == task_id).values(model_processing=processing_num))
        else:
            return await db.execute(update(TbVistaModelTaskDo).where(TbVistaModelTaskDo.id == task_id).values(model_status =running_status, model_name=model_name,model_path=model_path,start_time=start_time,end_time=end_time))

    @classmethod
    def sync_update_model_task_status(cls, db: session, task_id: int,processing_num: int):
        """
        根据参数配置id获取参数配置详细信息
        :param db: orm对象
        :param task_id: 任务id
        :param running_status: 运行状态
        :return: 参数配置信息对象
        """
        if processing_num:
            return db.execute(update(TbVistaModelTaskDo).where(TbVistaModelTaskDo.id == task_id).values(model_processing=processing_num))

    @classmethod
    async def get_model_task_list(cls, db: AsyncSession, query_object: VistaModelTaskPageQueryModel, is_page: bool = False):
        """
        根据查询参数获取参数配置列表信息

        :param db: orm对象
        :param query_object: 查询参数对象
        :param is_page: 是否开启分页
        :return: 参数配置列表信息对象
        """
        # 检索条件列表
        query = (
            select(TbVistaModelTaskDo)
            .where(
                # 任务名称
                TbVistaModelTaskDo.task_name.like(f'%{query_object.task_name}%') if query_object.task_name else True,
                # 模型名称
                TbVistaModelTaskDo.model_name.like(f'%{query_object.model_name}%') if query_object.model_name else True,
                # 创建时间
                TbVistaModelTaskDo.create_time.between(
                    datetime.combine(datetime.strptime(query_object.begin_time_str, '%Y-%m-%d %H:%M:%S'), time(00, 00, 00)),
                    datetime.combine(datetime.strptime(query_object.end_time_str, '%Y-%m-%d %H:%M:%S'), time(23, 59, 59)),
                ) if query_object.begin_time_str is not None and query_object.end_time_str  is not None  else True
            ).order_by(TbVistaModelTaskDo.create_time).distinct()
        )

        # 模型任务列表
        model_task_list = await PageUtil.paginate(db, query, query_object.page_num, query_object.page_size, is_page)

        return model_task_list

    @classmethod
    async def get_model_paths(cls, db: AsyncSession):
        """
        获取模型路径
        :param db: orm对象
        :return:
        """
        # 检索条件列表
        query = (
            select(TbVistaModelTaskDo.id,TbVistaModelTaskDo.model_path).where(TbVistaModelTaskDo.model_path !='' ).order_by(TbVistaModelTaskDo.create_time)
        )

        # 模型任务列表
        model_paths = await db.execute(query)

        return model_paths

    @classmethod
    async def add_model_task_dao(cls, db: AsyncSession, config: TbVistaModelTaskDo):
        """
        新增参数配置数据库操作

        :param db: orm对象
        :param config: 参数配置对象
        :return:
        """
        db_model_task = TbVistaModelTaskDo(**config.model_dump())
        db.add(db_model_task)
        await db.flush()

        return db_model_task

    @classmethod
    async def add_or_update_model_task_dao(cls, db: AsyncSession, model_task: TbVistaModelTaskModel):
        """
        新增参数配置数据库操作

        :param db: orm对象
        :param model_task: 参数配置对象
        :return:
        """
        if model_task.id:
            db_model_task = (await db.execute(select(TbVistaModelTaskDo).where(TbVistaModelTaskDo.id == id))).scalars().first()
            if db_model_task:
                db_model_task = await db.execute(update(TbVistaModelTaskDo).where(TbVistaModelTaskDo.id == model_task.id).values(model_task.model_dump()))
                await db.flush()
            else:
                raise ServiceException(message=f'更新模型任务{model_task.task_name}失败，模型任务不存在')
        else:
            generator = SnowflakeGenerator(datacenter_id=1, machine_id=1)
            # 设置唯一ID
            model_task.id = generator.generate_id()
            db_model_task = TbVistaModelTaskDo(**model_task.model_dump())
            db.add(db_model_task)
            await db.flush()

        return db_model_task

    @classmethod
    async def del_model_task_dao(cls, db: AsyncSession, task_id: int):
        """
        删除模型任务数据库操作

        :param db: orm对象
        :param task_id: 参数配置对象
        :return:
        """
        await db.execute(delete(TbVistaModelTaskDo).where(TbVistaModelTaskDo.id.in_([task_id])))

