
from datetime import time
from sqlalchemy import delete, select, update, insert
from sqlalchemy.ext.asyncio import AsyncSession
from src.model_service.entity.do.tb_vista_model_task_do import TbVistaModelTaskDo
from src.model_service.entity.do.tb_vista_train_data_do import TbVistaTrainDataDo
from src.model_service.entity.vo.tb_vista_model_task_vo import VistaModelTaskPageQueryModel, TbVistaModelTaskModel
from src.model_service.utils.page_util import PageUtil
from src.model_service.utils.time_format_util import get_standardized_time

import os
import pandas as pd
from datetime import datetime
from fastapi import Request, UploadFile
from src.model_service.config.env import UploadConfig
from src.model_service.exceptions.exception import ServiceException
from src.model_service.entity.vo.common_vo import CrudResponseModel, UploadResponseModel
from src.model_service.utils.upload_util import UploadUtil
from src.model_service.utils.snowflake_util import SnowflakeGenerator


class TbVistaTrainDataDao:
    """
    模型任务数据库操作层
    """

    @classmethod
    async def upload_train_data(cls, db: AsyncSession, label_mapping: dict, request: Request, file: UploadFile):
        """
        文件解析入库

        :param db: Request对象
        :param request: Request对象
        :param file: 上传文件对象
        :param label_mapping
        :return: 上传结果
        """
        if not UploadUtil.check_file_extension(file):
            raise ServiceException(message='文件类型不合法')
        else:
            relative_path = f'upload/{datetime.now().strftime("%Y")}/{datetime.now().strftime("%m")}/{datetime.now().strftime("%d")}'
            dir_path = os.path.join(UploadConfig.UPLOAD_PATH, relative_path)
            try:
                os.makedirs(dir_path)
            except FileExistsError:
                pass
            filename = f'{file.filename.rsplit(".", 1)[0]}_{datetime.now().strftime("%Y%m%d%H%M%S")}{UploadConfig.UPLOAD_MACHINE}{UploadUtil.generate_random_number()}.{file.filename.rsplit(".")[-1]}'
            filepath = os.path.join(dir_path, filename)

            # 备份文件到本地
            with open(filepath, 'wb') as f:
                # 流式写出大型文件，这里的10代表10MB
                for chunk in iter(lambda: file.file.read(1024 * 1024 * 10), b''):
                    f.write(chunk)

            # 解析文件记录入库
            f = open(filepath, "r", encoding="utf-8")
            data_lines = f.readlines()
            data_arr = []
            batch_index = 0
            batch_size = 1000
            generator = SnowflakeGenerator(datacenter_id=1, machine_id=1)
            # 设置唯一ID
            data_id = generator.generate_id()
            for data_line in data_lines:
                # 判断是否已达到提交标准
                if len(data_arr) == batch_size:
                    cls.buck_insert(db, data_arr)
                    data_arr = []
                    batch_index += 1
                # 处理数据集
                data_line_arr = data_line.split("|++|")
                sample_data_obj = {
                    "id": generator.generate_id(),
                    "data_id": data_id,
                    "content": data_line_arr[0],
                    "label_code": data_line_arr[1].strip() if data_line_arr[1].strip() not in label_mapping else label_mapping[data_line_arr[1].strip()],
                    "label_name": data_line_arr[1].strip(),
                    "is_train": "0",
                    "create_time": get_standardized_time(),
                    "update_time": get_standardized_time()
                }
                data_arr.append(sample_data_obj)

            if len(data_arr) != 0:
                await cls.buck_insert_data(db, data_arr)
                data_arr = []
                batch_index += 1

            f.close()
            return CrudResponseModel(
                is_success=True,
                result=UploadResponseModel(
                    file_name=f'{UploadConfig.UPLOAD_PREFIX}/{relative_path}/{filename}',
                    new_file_name=filename,
                    original_filename=file.filename,
                    url=f'{request.base_url}{UploadConfig.UPLOAD_PREFIX[1:]}/{relative_path}/{filename}',
                ),
                message='上传成功',
            )

    @classmethod
    async def buck_insert_data(cls, db:AsyncSession, data):
        stmt = insert(TbVistaTrainDataDo).values(data)
        await db.execute(stmt)
        await db.commit()


    @classmethod
    async def get_dataframe(cls, db:AsyncSession, data_id: int):
        data_arr = []
        result = await db.execute(select(TbVistaTrainDataDo).where(TbVistaTrainDataDo.data_id == data_id))
        for row in result:
            data_arr.append({
                "content": row[0].content,
                "label": row[0].label_code
            })
        return pd.DataFrame(data_arr)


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
    async def update_model_task_status(cls, db: AsyncSession, task_id: int, running_status: int):
        """
        根据参数配置id获取参数配置详细信息

        :param db: orm对象
        :param task_id: 任务id
        :param running_status: 运行状态
        :return: 参数配置信息对象
        """

        return await db.execute(update(TbVistaModelTaskDo).where(TbVistaModelTaskDo.id == task_id).values(TbVistaModelTaskDo.model_status == running_status))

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

