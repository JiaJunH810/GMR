
import mink
import mujoco as mj
import numpy as np
import json
from scipy.spatial.transform import Rotation as R
from .params import ROBOT_XML_DICT, IK_CONFIG_DICT
from rich import print

class GeneralMotionRetargeting:
    """General Motion Retargeting (GMR).
    """
    def __init__(
        self,
        src_human: str, # 源人类动作格式smplx
        tgt_robot: str, # 目标机器人型号
        actual_human_height: float = None,  # 真实人类的身高（用于比例缩放）
        solver: str="daqp", # change from "quadprog" to "daqp".  逆运动学求解器类型
        damping: float=5e-1, # change from 1e-1 to 1e-2.
        verbose: bool=True,
        use_velocity_limit: bool=False,
    ) -> None:

        # load the robot model
        self.xml_file = str(ROBOT_XML_DICT[tgt_robot])
        if verbose:
            print("Use robot model: ", self.xml_file)
        self.model = mj.MjModel.from_xml_path(self.xml_file)
        
        # Print DoF names in order
        print("[GMR] Robot Degrees of Freedom (DoF) names and their order:")
        self.robot_dof_names = {}
        for i in range(self.model.nv):  # 'nv' is the number of DoFs
            dof_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_JOINT, self.model.dof_jntid[i])
            self.robot_dof_names[dof_name] = i
            if verbose:
                print(f"DoF {i}: {dof_name}")
            
            
        print("[GMR] Robot Body names and their IDs:")
        self.robot_body_names = {}
        for i in range(self.model.nbody):  # 'nbody' is the number of bodies
            body_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, i)
            self.robot_body_names[body_name] = i
            if verbose:
                print(f"Body ID {i}: {body_name}")
        
        print("[GMR] Robot Motor (Actuator) names and their IDs:")
        self.robot_motor_names = {}
        for i in range(self.model.nu):  # 'nu' is the number of actuators (motors)
            motor_name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_ACTUATOR, i)
            self.robot_motor_names[motor_name] = i
            if verbose:
                print(f"Motor ID {i}: {motor_name}")

        # Load the IK config
        # 加载逆动力学配置文件, 这个文件描述了人类格式如何映射到机器人身上的配置文件
        with open(IK_CONFIG_DICT[src_human][tgt_robot]) as f:
            ik_config = json.load(f)
        if verbose:
            print("Use IK config: ", IK_CONFIG_DICT[src_human][tgt_robot])
        
        # compute the scale ratio based on given human height and the assumption in the IK config
        '''
        ik_config["human_height_assumption"]这个参数时人类在映射到机器人配置时，先假设的人类身高
        这里会根据实际算出的人类身高与假设的人类身高，然后对机器人等比例缩放
        '''
        if actual_human_height is not None:
            ratio = actual_human_height / ik_config["human_height_assumption"]
        else:
            ratio = 1.0
            
        # adjust the human scale table
        # 直接修改各个身体部位的“空间距离缩放比例”
        for key in ik_config["human_scale_table"].keys():
            ik_config["human_scale_table"][key] = ik_config["human_scale_table"][key] * ratio
    

        # used for retargeting
        # 人体连杆对应到机器人连杆的表。准备了两张？
        self.ik_match_table1 = ik_config["ik_match_table1"]
        self.ik_match_table2 = ik_config["ik_match_table2"]

        self.human_root_name = ik_config["human_root_name"] # 人体根
        self.robot_root_name = ik_config["robot_root_name"] # 机器人根
        self.use_ik_match_table1 = ik_config["use_ik_match_table1"]
        self.use_ik_match_table2 = ik_config["use_ik_match_table2"]
        self.human_scale_table = ik_config["human_scale_table"]
        self.ground = ik_config["ground_height"] * np.array([0, 0, 1])  # 调节地面绝对高度

        self.max_iter = 10

        self.solver = solver
        self.damping = damping

        self.human_body_to_task1 = {}
        self.human_body_to_task2 = {}
        self.pos_offsets1 = {}
        self.rot_offsets1 = {}
        self.pos_offsets2 = {}
        self.rot_offsets2 = {}

        self.task_errors1 = {}
        self.task_errors2 = {}

        # 关节位置限制，根据xml中的数据
        self.ik_limits = [mink.ConfigurationLimit(self.model)]
        # 关节速度限制：3Π弧度/秒 
        if use_velocity_limit:
            VELOCITY_LIMITS = {k: 3*np.pi for k in self.robot_motor_names.keys()}
            self.ik_limits.append(mink.VelocityLimit(self.model, VELOCITY_LIMITS)) 
            
        self.setup_retarget_configuration()
        
        self.ground_offset = 0.0

    def setup_retarget_configuration(self):
        self.configuration = mink.Configuration(self.model) # 封装了机器人的当前状态(关节角度，位置，速度)
    
        self.tasks1 = []
        self.tasks2 = []
        
        # frame_name为机器人连杆名称
        for frame_name, entry in self.ik_match_table1.items():
            # body_name为人体连杆名称
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = entry
            if pos_weight != 0 or rot_weight != 0:
                task = mink.FrameTask(  # 给定不同连杆的位置权重和朝向权重
                    frame_name=frame_name,
                    frame_type="body",
                    position_cost=pos_weight,
                    orientation_cost=rot_weight,
                    lm_damping=1,   # 防止计算出的关节角度抖动太厉害
                )
                self.human_body_to_task1[body_name] = task
                # 这里有个微调，目的是什么呢？
                self.pos_offsets1[body_name] = np.array(pos_offset) - self.ground
                self.rot_offsets1[body_name] = R.from_quat(
                    rot_offset, scalar_first=True
                )
                self.tasks1.append(task)
                self.task_errors1[task] = []
        
        for frame_name, entry in self.ik_match_table2.items():
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = entry
            if pos_weight != 0 or rot_weight != 0:
                task = mink.FrameTask(
                    frame_name=frame_name,
                    frame_type="body",
                    position_cost=pos_weight,
                    orientation_cost=rot_weight,
                    lm_damping=1,
                )
                self.human_body_to_task2[body_name] = task
                self.pos_offsets2[body_name] = np.array(pos_offset) - self.ground
                self.rot_offsets2[body_name] = R.from_quat(
                    rot_offset, scalar_first=True
                )
                self.tasks2.append(task)
                self.task_errors2[task] = []

  
    def update_targets(self, human_data, offset_to_ground=False):
        # scale human data in local frame
        human_data = self.to_numpy(human_data)
        # 更新human_data数据的关节位置，将根关节位置直接缩放，其余关节位置相对于根关节位置缩放
        human_data = self.scale_human_data(human_data, self.human_root_name, self.human_scale_table) 
        # 微调机器人关节的位置和朝向
        human_data = self.offset_human_data(human_data, self.pos_offsets1, self.rot_offsets1)
        # 地面偏移
        human_data = self.apply_ground_offset(human_data)
        if offset_to_ground:
            human_data = self.offset_human_data_to_ground(human_data)
        self.scaled_human_data = human_data

        # 对每个关节设置任务，设置为之前调好的pos和rot
        if self.use_ik_match_table1:
            for body_name in self.human_body_to_task1.keys():
                task = self.human_body_to_task1[body_name]
                pos, rot = human_data[body_name]
                task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(rot), pos))
        
        if self.use_ik_match_table2:
            for body_name in self.human_body_to_task2.keys():
                task = self.human_body_to_task2[body_name]
                pos, rot = human_data[body_name]
                task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(rot), pos))
            
            
    def retarget(self, human_data, offset_to_ground=False):
        # Update the task targets
        # 获得了每个关节应该放到什么位置、朝向哪里
        self.update_targets(human_data, offset_to_ground)

        '''
        使用两个table,进行一阶段和二阶段优化
        一阶段先对关键位置（如骨盆）进行优化
        二阶段再对细节方面优化
        '''
        # 使用IK，转动关节角度，让其逼近上面设置好的位置和朝向(为什么不直接设置呢，因为设置的很可能是不精确的，所以只需逼近即可)，当很逼近后，那么此时的即为关节角度
        if self.use_ik_match_table1:
            # Solve the IK problem
            curr_error = self.error1()  # 检查机器人当前各个部位的位置/朝向，与之前设定的目标姿态差距有多大
            dt = self.configuration.model.opt.timestep
            # 根据当前机器人的状态和目标，计算出每个关节应转动的速度
            vel1 = mink.solve_ik(
                self.configuration, self.tasks1, dt, self.solver, self.damping, self.ik_limits
            )
            self.configuration.integrate_inplace(vel1, dt)  # 把速度积分成角度
            next_error = self.error1()
            num_iter = 0
            while curr_error - next_error > 0.001 and num_iter < self.max_iter:
                curr_error = next_error
                dt = self.configuration.model.opt.timestep
                vel1 = mink.solve_ik(
                    self.configuration, self.tasks1, dt, self.solver, self.damping, self.ik_limits
                )
                self.configuration.integrate_inplace(vel1, dt)
                next_error = self.error1()
                num_iter += 1

        if self.use_ik_match_table2:
            curr_error = self.error2()
            dt = self.configuration.model.opt.timestep
            vel2 = mink.solve_ik(
                self.configuration, self.tasks2, dt, self.solver, self.damping, self.ik_limits
            )
            self.configuration.integrate_inplace(vel2, dt)
            next_error = self.error2()
            num_iter = 0
            while curr_error - next_error > 0.001 and num_iter < self.max_iter:
                curr_error = next_error
                # Solve the IK problem with the second task
                dt = self.configuration.model.opt.timestep
                vel2 = mink.solve_ik(
                    self.configuration, self.tasks2, dt, self.solver, self.damping, self.ik_limits
                )
                self.configuration.integrate_inplace(vel2, dt)
                
                next_error = self.error2()
                num_iter += 1
                
            
        return self.configuration.data.qpos.copy()
    
    def retarget_ikconfig(self, human_data, offset_to_ground: bool = False, frame_dt_target: float = None):
        """
        做法A + 固定目标帧时长版本：
        - 一帧内按 MuJoCo 的 opt.timestep 进行若干 mini-step（子步）求解；
        - 直到累计时间 sum_dt ≈ frame_dt_target（最后一个子步用剩余时间截断）；
        - 对每个 mini-step 的广义速度 qvel_k 进行时间加权平均，得到本帧的 avg_qvel；
        - 返回 (qpos_end, last_qvel, avg_qvel)；
        - 同时把 avg_qvel 写回 self.configuration.data.qvel，累计时长写入 self.last_frame_dt。
        
        速度语义（保持与 MuJoCo free 关节一致）：
            qvel[:3] = root 角速度（body frame）
            qvel[3:6] = root 线速度（world frame）
            qvel[6:]  = 各关节速度
        """
        # 1) 刷新 IK 目标
        self.update_targets(human_data, offset_to_ground)

        # 2) 目标帧时长与子步时长
        opt_dt = float(self.configuration.model.opt.timestep)
        if frame_dt_target is None or frame_dt_target <= 0.0:
            # 未指定则退化为一个子步（不推荐，建议外部传 1.0/fps）
            frame_dt_target = opt_dt

        # 3) 帧平均速度累加器
        sum_qvel = np.zeros(self.configuration.model.nv, dtype=float)
        sum_dt = 0.0
        last_qvel = None

        # 小工具：执行一次 IK 子步并做时间加权累计
        def _one_step(tasks, dt_k):
            nonlocal sum_qvel, sum_dt, last_qvel
            vel = mink.solve_ik(
                self.configuration, tasks, dt_k, self.solver, self.damping, self.ik_limits
            )
            # 积分推进 qpos
            self.configuration.integrate_inplace(vel, dt_k)
            # 帧平均分子分母累计
            sum_qvel += vel * dt_k
            sum_dt += dt_k
            last_qvel = vel
            return vel

        # 4) 时间循环：累计到恰好 frame_dt_target
        #    每个 while 迭代里，依次对 tasks1、tasks2 各推进最多一个子步（若开启）
        while sum_dt + 1e-12 < frame_dt_target:
            rem = frame_dt_target - sum_dt
            dt_k = min(opt_dt, rem)

            did_any = False

            # 第一阶段（若启用）
            if self.use_ik_match_table1 and sum_dt + 1e-12 < frame_dt_target:
                _ = _one_step(self.tasks1, dt_k)
                did_any = True

            # 可能还剩一点时间，再给第二阶段推进一次
            rem2 = frame_dt_target - sum_dt
            if self.use_ik_match_table2 and rem2 > 1e-12:
                dt_k2 = min(opt_dt, rem2)
                _ = _one_step(self.tasks2, dt_k2)
                did_any = True

            # 如果两阶段都没启用（极端兜底），用零速度把剩余时间“填满”
            if not did_any:
                last_qvel = np.zeros(self.configuration.model.nv, dtype=float)
                sum_dt = frame_dt_target  # 不改变 qpos，只让时间对齐
                break

        # 5) 若本帧没有任何推进（极少见），速度置零；否则做时间加权平均
        if last_qvel is None:
            last_qvel = np.zeros(self.configuration.model.nv, dtype=float)

        avg_qvel = (sum_qvel / max(sum_dt, 1e-12)).astype(float)

        # 6) 写回 data，记录本帧累计时长（应≈frame_dt_target）
        self.configuration.data.qvel[:] = avg_qvel
        self.last_frame_dt = float(sum_dt)

        # 7) 返回：当前帧末 qpos、最后一个子步瞬时 qvel（诊断用）、以及本帧平均 qvel（推荐导出）
        return self.configuration.data.qpos.copy(), last_qvel.copy(), avg_qvel.copy()     


    def error1(self):
        return np.linalg.norm(
            np.concatenate(
                [task.compute_error(self.configuration) for task in self.tasks1]
            )
        )
    
    def error2(self):
        return np.linalg.norm(
            np.concatenate(
                [task.compute_error(self.configuration) for task in self.tasks2]
            )
        )


    def to_numpy(self, human_data):
        for body_name in human_data.keys():
            human_data[body_name] = [np.asarray(human_data[body_name][0]), np.asarray(human_data[body_name][1])]
        return human_data


    def scale_human_data(self, human_data, human_root_name, human_scale_table):
        
        human_data_local = {}
        root_pos, root_quat = human_data[human_root_name]
        
        # scale root
        scaled_root_pos = human_scale_table[human_root_name] * root_pos # 对根位置进行缩放
        
        # scale other body parts in local frame
        for body_name in human_data.keys():
            if body_name not in human_scale_table:
                continue
            if body_name == human_root_name:
                continue
            else:
                # transform to local frame (only position)
                # 其他连杆位置要相对于根局部缩放
                human_data_local[body_name] = (human_data[body_name][0] - root_pos) * human_scale_table[body_name]
            
        # transform the human data back to the global frame
        # 更新human_data数据为每个关节位置缩放后的数据
        human_data_global = {human_root_name: (scaled_root_pos, root_quat)}
        for body_name in human_data_local.keys():
            human_data_global[body_name] = (human_data_local[body_name] + scaled_root_pos, human_data[body_name][1])

        return human_data_global
    
    def offset_human_data(self, human_data, pos_offsets, rot_offsets):
        """the pos offsets are applied in the local frame"""
        offset_human_data = {}
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            offset_human_data[body_name] = [pos, quat]
            # apply rotation offset first
            '''
            rot_offsets微调每个关节旋转角度, 比如初始人体手腕是垂直向下，而机器人是内旋的
            pos_offsets微调每个关节位置，比如人体手腕连接是在腕骨中心，而机器人控制手腕时偏手掌中心
            '''
            updated_quat = (R.from_quat(quat, scalar_first=True) * rot_offsets[body_name]).as_quat(scalar_first=True)
            offset_human_data[body_name][1] = updated_quat
            
            local_offset = pos_offsets[body_name]
            # compute the global position offset using the updated rotation
            global_pos_offset = R.from_quat(updated_quat, scalar_first=True).apply(local_offset)
            
            offset_human_data[body_name][0] = pos + global_pos_offset
           
        return offset_human_data
            
    def offset_human_data_to_ground(self, human_data):
        """find the lowest point of the human data and offset the human data to the ground"""
        offset_human_data = {}
        ground_offset = 0.1
        lowest_pos = np.inf

        for body_name in human_data.keys():
            # only consider the foot/Foot
            if "Foot" not in body_name and "foot" not in body_name:
                continue
            pos, quat = human_data[body_name]
            if pos[2] < lowest_pos:
                lowest_pos = pos[2]
                lowest_body_name = body_name
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            offset_human_data[body_name] = [pos, quat]
            offset_human_data[body_name][0] = pos - np.array([0, 0, lowest_pos]) + np.array([0, 0, ground_offset])
        return offset_human_data

    def set_ground_offset(self, ground_offset):
        self.ground_offset = ground_offset

    def apply_ground_offset(self, human_data):
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            human_data[body_name][0] = pos - np.array([0, 0, self.ground_offset])
        return human_data
