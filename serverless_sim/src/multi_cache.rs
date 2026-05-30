use std::collections::{HashMap, HashSet};

use crate::{
    cache::InstanceCachePolicy,
    config::Config,
    fn_dag::{DagId, EnvFnExt, FnId},
    node::{EnvNodeExt, NodeId},
    request::{ReqId, Request},
    sim_env::SimEnv,
};

/// 三层缓存类型
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum CacheLevel {
    Data,
    Container,
    Snapshot,
}

/// 一帧内的命中统计
#[derive(Default, Clone, Debug)]
pub struct FrameCacheStats {
    /// 本帧产生的总请求数（用于从请求视角做归一化）
    pub total_reqs: usize,
    /// 本帧多级缓存被访问的总次数（一次调度视为一次访问）
    pub total_accesses: usize,
    /// 数据缓存层命中次数
    pub data_hits: usize,
    /// 容器缓存层命中次数
    pub container_hits: usize,
    /// 快照缓存层命中次数
    pub snapshot_hits: usize,
}

/// 全局资源划分方案（抽象比例，不直接等于物理内存）
#[derive(Clone, Debug)]
pub struct ResourceSplit {
    pub data_ratio: f32,
    pub container_ratio: f32,
    pub snapshot_ratio: f32,
}

impl ResourceSplit {
    pub fn normalized(mut self) -> Self {
        let sum = self.data_ratio + self.container_ratio + self.snapshot_ratio;
        if sum <= 0.0 {
            self.data_ratio = 0.3;
            self.container_ratio = 0.5;
            self.snapshot_ratio = 0.2;
        } else {
            self.data_ratio /= sum;
            self.container_ratio /= sum;
            self.snapshot_ratio /= sum;
        }
        self
    }
}

/// 纵向协同的决策结果
#[derive(Default, Clone, Debug)]
pub struct VerticalDecision {
    pub hit_level: Option<CacheLevel>,
    /// 需要预热的 (FnId, NodeId)
    pub prewarm_containers: Vec<(FnId, NodeId)>,
    /// 需要创建 / 保持的快照 (FnId, NodeId)
    pub snapshot_candidates: Vec<(FnId, NodeId)>,
    /// 需要提升优先级的数据键（这里只给出 FnId 级别的示例）
    pub hot_data_keys: Vec<FnId>,
}

/// 多级缓存协同控制器抽象
pub trait MultiLevelCacheController {
    /// 请求刚生成时的纵向协同（预测 + 预热）
    fn on_requests_generated(&mut self, env: &SimEnv, new_req_ids: &[ReqId]);

    /// 某个 (req, fn) 被调度到具体节点时的纵向协同决策
    fn on_fn_scheduled(&mut self, env: &SimEnv, req_id: ReqId, fn_id: FnId, node_id: NodeId);

    /// 容器加载时记录访问结果（在 try_load_container 中调用，仅当为任务加载容器时）
    fn record_container_cache_access(&mut self, hit: bool);

    /// 每帧结束时的横向协同（更新 ResourceSplit 等）
    fn on_frame_end(&mut self, env: &SimEnv);

    /// 方便外部查询本帧的缓存命中结果和资源分配（对应你的框架输出）
    fn frame_stats(&self) -> &FrameCacheStats;
    fn resource_split(&self) -> &ResourceSplit;
}

/// 一个简单的启发式实现：
/// - 纵向：
///   - 请求到达时：根据 DAG 结构，简单预热首函数的容器；
///   - 函数调度时：检查是否已有容器，有则记为容器缓存命中；
/// - 横向：
///   - 根据 CPU/MEM 利用率调 ResourceSplit（高负载更偏向容器 + 快照）。
pub struct SimpleMultiLevelCacheController {
    frame_stats: FrameCacheStats,
    resource_split: ResourceSplit,
    /// 记录本帧刚生成的请求（可用于更复杂策略）
    pending_reqs: HashSet<ReqId>,
    /// 数据缓存层的内部策略，与容器缓存层保持一致
    #[allow(dead_code)]
    data_cache_policy: Box<dyn InstanceCachePolicy<FnId>>,
    /// 快照缓存层的内部策略，与容器缓存层保持一致
    #[allow(dead_code)]
    snapshot_cache_policy: Box<dyn InstanceCachePolicy<FnId>>,
}

impl SimpleMultiLevelCacheController {
    /// 通过 Config 中的 instance cache 配置，统一三层缓存的淘汰策略
    pub fn new(config: &Config) -> Self {
        Self {
            frame_stats: FrameCacheStats::default(),
            resource_split: ResourceSplit {
                data_ratio: 0.2,
                container_ratio: 0.6,
                snapshot_ratio: 0.2,
            }
            .normalized(),
            pending_reqs: HashSet::new(),
            data_cache_policy: config.mech.new_instance_cache_policy(),
            snapshot_cache_policy: config.mech.new_instance_cache_policy(),
        }
    }

    fn pick_least_loaded_node(env: &SimEnv) -> Option<NodeId> {
        use crate::node::EnvNodeExt;
        let nodes = env.nodes();
        nodes
            .iter()
            .min_by(|a, b| a.cmp_rsc_used(b))
            .map(|n| n.node_id())
    }
}

impl MultiLevelCacheController for SimpleMultiLevelCacheController {
    fn on_requests_generated(&mut self, env: &SimEnv, new_req_ids: &[ReqId]) {
        use crate::with_env_sub::WithEnvCore;

        for &req_id in new_req_ids {
            self.frame_stats.total_reqs += 1;
            self.pending_reqs.insert(req_id);

            let req = env.request(req_id);
            let dag_i: DagId = req.dag_i;
            drop(req);

            // 简单策略：对每个 DAG 的入口函数，在最空闲节点上预热容器
            if let Some(best_node) = Self::pick_least_loaded_node(env) {
                let dag = env.dag(dag_i);
                let mut walker = dag.new_dag_walker();
                while let Some(fngi) = walker.next(&dag.dag_inner) {
                    let fnid = dag.dag_inner[fngi];
                    // 父节点为空 => 入口函数
                    if env.func(fnid).parent_fns(env).is_empty() {
                        // 简单直接调用预热接口（真正生效的是容器缓存层）
                        let mut node = env.node_mut(best_node);
                        node.pre_load_container(fnid, env);
                    }
                }
            }
        }
    }

    fn on_fn_scheduled(&mut self, env: &SimEnv, req_id: ReqId, fn_id: FnId, node_id: NodeId) {
        use crate::node::EnvNodeExt;

        // 视为一次多级缓存访问
        // 统计移至 record_container_cache_access（在 load_container 路径）
        // 这里体现“请求到达 -> 容器缓存层优先”的纵向协同：
        // 调度时检查 node 上是否已有 fn 的容器，有则认为命中容器缓存。
        let _ = (env, node_id, fn_id);
        if false {
            // 容器缓存未命中：这里可以选择
            // 1) 标记需要从快照恢复
            // 2) 或者后续统计为“冷启动”
            // 先只做统计占位
        }

        // 数据缓存/快照缓存的命中，目前仅做抽象统计；
        // 若后续你在数据传输/冷启动路径里判断真正命中，再回调控制器更新对应计数即可。
        let _ = req_id;
    }

    fn record_container_cache_access(&mut self, hit: bool) {
        self.frame_stats.total_accesses += 1;
        if hit {
            self.frame_stats.container_hits += 1;
        }
    }

    fn on_frame_end(&mut self, env: &SimEnv) {
        use crate::node::EnvNodeExt;

        // 根据 CPU/MEM 压力调整资源比例（横向协同）
        let nodes = env.nodes();
        let mut cpu_used = 0.0;
        let mut mem_used = 0.0;
        let mut cpu_cap = 0.0;
        let mut mem_cap = 0.0;

        for n in nodes.iter() {
            cpu_used += n.cpu;
            mem_used += n.unready_mem();
            cpu_cap += n.rsc_limit.cpu;
            mem_cap += n.rsc_limit.mem;
        }

        let cpu_load = if cpu_cap > 0.0 {
            cpu_used / cpu_cap
        } else {
            0.0
        };
        let mem_load = if mem_cap > 0.0 {
            mem_used / mem_cap
        } else {
            0.0
        };
        let load = cpu_load.max(mem_load);

        self.resource_split = if load > 0.8 {
            // 高负载：加大容器+快照（减少冷启动和远程数据）
            ResourceSplit {
                data_ratio: 0.15,
                container_ratio: 0.6,
                snapshot_ratio: 0.25,
            }
        } else if load < 0.3 {
            // 低负载：给更多空间给数据/快照，做更激进的预热
            ResourceSplit {
                data_ratio: 0.3,
                container_ratio: 0.4,
                snapshot_ratio: 0.3,
            }
        } else {
            // 中等负载：均衡
            ResourceSplit {
                data_ratio: 0.25,
                container_ratio: 0.5,
                snapshot_ratio: 0.25,
            }
        }
        .normalized();

        // 清理本帧状态
        self.pending_reqs.clear();
        self.frame_stats = FrameCacheStats::default();
    }

    fn frame_stats(&self) -> &FrameCacheStats {
        &self.frame_stats
    }

    fn resource_split(&self) -> &ResourceSplit {
        &self.resource_split
    }
}
