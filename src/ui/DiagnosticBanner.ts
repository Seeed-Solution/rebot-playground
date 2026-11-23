/**
 * Failure diagnosis banner: failure code badge, root cause, and the parameter change to try.
 */

import type { EpisodeRunResult, FailureVisualSpec, JobRunConfig, LoadoutSlotId } from '../adapters/types.ts';
import { getLang, pick, t } from '../i18n/index.ts';
import { el, fmt } from './dom.ts';
import { computeDynamicClearance, computeVisionIonBudget, resolveVisionPipeline } from '../engine/levels.ts';
import { slotTitle } from './LoadoutDeck.ts';

export interface DiagContext {
  config?: JobRunConfig;
  faultSlots?: ReadonlySet<LoadoutSlotId>;
  onOpenSlot?: (slot: LoadoutSlotId) => void;
}

interface Guidance {
  cause: { zh: string; en: string };
  fix: { zh: string; en: string };
}

function guidanceFor(
  code: string,
  sceneId: string,
  message = '',
  config?: JobRunConfig,
  finalIo?: Record<string, boolean | number>
): Guidance {
  const coffee = sceneId.includes('coffee') || sceneId.includes('level1') || sceneId.includes('level2');
  const vision = config ? resolveVisionPipeline(config) : null;
  switch (code) {
    case 'ION_BUDGET_EXCEEDED': {
      const used = vision ? computeVisionIonBudget(vision).usedMb : null;
      const usedZh = used !== null ? `当前管线占用 ${fmt(used, 1)} MB，` : '';
      const usedEn = used !== null ? `The pipeline needs ${fmt(used, 1)} MB; ` : '';
      return {
        cause: {
          zh: `${usedZh}超出 reCamera SG2002 的 62.9 MB ION 内存上限（基础运行时 21.5 MB + 安全预留 8.0 MB 固定占用），模型无法同时加载。`,
          en: `${usedEn}this exceeds the reCamera SG2002 62.9 MB ION memory limit (21.5 MB base runtime + 8.0 MB reserve are fixed), so the models cannot load together.`,
        },
        fix: {
          zh: '在 02 reCamera 视觉插槽关闭深度估计 (−20.5 MB)，或把 YOLO 实例分割 (19.5 MB) 换成 YOLO 检测 (8.5 MB) / 旋转框 (8.0 MB)，让 ION 条回到 62.9 MB 以内。',
          en: 'In slot 02 reCamera Vision, turn off Depth Estimation (−20.5 MB) or swap YOLO Segment (19.5 MB) for YOLO Detect (8.5 MB) / OBB (8.0 MB) until the ION bar is under 62.9 MB.',
        },
      };
    }
    case 'TASK_UNSUPPORTED': {
      const mask = /mask focus/i.test(message) || (!!vision && vision.maskFocus && vision.detector !== 'yolo_segment');
      if (mask) {
        return {
          cause: {
            zh: '掩码聚焦需要实例分割掩码，但当前检测算子只输出检测框，没有掩码可用。',
            en: 'Mask Focus needs an instance mask, but the current detector only outputs boxes.',
          },
          fix: {
            zh: '在 02 reCamera 视觉插槽把检测算子切换为 YOLO 实例分割 (yolo_segment)，或关闭掩码聚焦。',
            en: 'In slot 02 reCamera Vision, switch the detector to YOLO Segment (yolo_segment) or turn Mask Focus off.',
          },
        };
      }
      return {
        cause: {
          zh: 'ArUco 靶标定位只能识别贴有二维码靶标的工件，扫描区内的纸杯 / PCB 上没有靶标。',
          en: 'ArUco fiducial localization only works on parts carrying a fiducial tag; the cup / PCB in view has none.',
        },
        fix: {
          zh: sceneId === 'level5_policy' ? '选择「实时闭环追踪」(YOLO + 策略伺服)。' : '选择「目标识别对准」(YOLO) 或「实时闭环追踪」。',
          en: sceneId === 'level5_policy' ? 'Choose Closed-Loop ONNX (YOLO + policy servo).' : 'Choose YOLO Target Align or Closed-Loop ONNX.',
        },
      };
    }
    case 'NOT_HOLDING':
      if (sceneId === 'level2_vision') {
        const blind = vision ? vision.detector === 'none' && !vision.onnxServo : /blind/i.test(message);
        if (blind) {
          return {
            cause: {
              zh: '纸杯偏离标称取杯垫，「固定点位盲抓」仍按示教点下探，扑空。',
              en: 'The cup sits off the nominal mat; Fixed Blind Pose still descends on the taught point and misses.',
            },
            fix: {
              zh: '在 02 reCamera 视觉插槽选择「目标识别对准」(YOLO, 38.0 MB)，由腕部相机定位纸杯后再抓取。',
              en: 'In slot 02 reCamera Vision choose YOLO Target Align (38.0 MB) so the wrist camera localizes the cup before grasping.',
            },
          };
        }
        if (config && config.toolId !== 'wide_cup_gripper') {
          return {
            cause: { zh: '视觉已定位纸杯，但标准窄爪接触面积不足，转移中滑脱。', en: 'Vision localized the cup, but the narrow jaws have too little contact area; it slipped in transit.' },
            fix: { zh: '在 01 末端夹具插槽切换为环口托杯夹爪 (Cup Ring Holder)。', en: 'In slot 01 End-Effector switch to the Cup Ring Holder.' },
          };
        }
      }
      if (sceneId === 'level5_policy') {
        return {
          cause: { zh: '来料位置漂移，开环示教点偏离 PCB 中心，吸嘴未建立真空。', en: 'Infeed position drifted; the taught open-loop pick point missed the PCB centre, so suction never sealed.' },
          fix: { zh: '开启 ONNX 视觉闭环策略，由俯视相机修正吸取位置。', en: 'Enable ONNX Policy so the overhead camera corrects the pick position.' },
        };
      }
      return coffee
        ? {
            cause: { zh: '标准窄爪与 48mm 纸杯接触面积不足，转移中滑脱。', en: 'Narrow jaws have too little contact area on the 48 mm paper cup; it slipped in transit.' },
            fix: { zh: '切换为环口托杯夹爪 (Cup Ring Holder)：两个半环合拢成整圈托住杯身，限位块防止夹扁纸杯，转移中不滑脱。', en: 'Switch to the Cup Ring Holder: two half-rings close into a full collar around the cup, with limit stops so it cannot crush the cup or slip in transit.' },
          }
        : {
            cause: { zh: '工件未被抓住或搬运中脱落。', en: 'Workpiece was not grasped or dropped in transit.' },
            fix: { zh: '确认末端工具与工件匹配：PCB 用真空吸嘴，纸杯用环口托杯夹爪（整圈托杯，防滑脱、防夹扁）。', en: 'Match the tool to the part: vacuum suction for PCBs, the Cup Ring Holder for cups (full collar; no slip, no crushing).' },
          };
    case 'COLLISION':
      if (sceneId === 'level2_speed') {
        return {
          cause: { zh: '高速直线穿越咖啡机立柱，发生硬碰撞。', en: 'High-speed straight transit crossed the espresso column and hit it.' },
          fix: { zh: '速度比例降至 ≤ 0.4、直线速度 ≤ 0.05 m/s，并开启禁入区与碰撞检测保护。', en: 'Reduce speed scale <= 0.4 and linear speed <= 0.05 m/s; enable keep-out zones and collision guard.' },
        };
      }
      if (sceneId === 'level3_pcb') {
        const dyn = config
          ? computeDynamicClearance(config.viaPointZ ?? 0.11, config.speedScale ?? 0.35, config.linearSpeedMps ?? 0.04)
          : null;
        if (finalIo?.shuttle_crash === 1 || /COLLISION_SHUTTLE/i.test(message)) {
          return {
            cause: {
              zh: '绕行途中邻站气动滑台伸出；因关闭了接触力矩急停，电机持续硬顶滑台并撞落吸盘上的 PCB。',
              en: 'Adjacent pneumatic shuttle extended into the bypass corridor; with Collision Guard off, motors pushed hard into the shuttle and knocked the PCB loose.',
            },
            fix: {
              zh: '在 04 安全与逻辑插槽开启「接触力矩急停」：轻触即暂停等待 0.6s 滑台缩回后自动续跑。',
              en: 'Enable Torque Impact Stop (Collision Guard) in slot 04 Safety so the arm pauses cleanly until the shuttle retracts and auto-resumes.',
            },
          };
        }
        if (finalIo?.speed_lag_clip === 1 || dyn?.lagInducedClip) {
          return {
            cause: {
              zh: '过渡点高度静态虽高于隔板，但高速运行时伺服跟随滞后造成拐角下垂，使实际过板净高跌破 75mm 并擦撞隔板。',
              en: 'Static viaPointZ was above the divider, but high-speed servo lag caused corner sag that dropped effective clearance below 75mm and struck the divider wall.',
            },
            fix: {
              zh: '在 03 工艺参数插槽将速度降至 ≤ 0.45×（消除拐角滞后下垂），或继续提高过渡点高度补偿动态下垂。',
              en: 'Lower speed <= 0.45x in slot 03 Motion to eliminate corner sag, or raise viaPointZ higher to compensate.',
            },
          };
        }
        if ((config && !config.keepoutActive) || /aoi_column/i.test(message)) {
          return {
            cause: {
              zh: '电子围栏未启用，机械臂沿直连捷径跨越时撞上 150mm 高架扫码立柱（仅调高 Z 轴无法越过）。',
              en: 'Keep-out Fence is off; direct shortcut struck the 150mm overhead AOI pillar (raising Z alone cannot clear it).',
            },
            fix: {
              zh: '在 04 安全与逻辑插槽开启「电子围栏绕行」：红框禁区生效后，规划器将自动转向内侧安全通道绕行。',
              en: 'Enable Keep-out Fence in slot 04 Safety so the planner automatically detours laterally around the 150mm AOI pillar.',
            },
          };
        }
      }
      return {
        cause: {
          zh: '运动轨迹可能与治具、隔板或禁入区内的障碍物发生接触，具体接触信息见下方引擎消息。',
          en: 'The motion path likely contacted a fixture, divider or keep-out obstacle; see the engine message below for contact details.',
        },
        fix: {
          zh: '开启禁入区，提高过渡点高度（如 ≥ 0.11 m），并降低速度比例后重试。',
          en: 'Enable keep-out zones, raise viaPointZ (e.g. >= 0.11 m) and reduce speed scale, then retry.',
        },
      };
    case 'WORKSPACE_VIOLATION':
      return {
        cause: { zh: '规划路径进入禁入盒或超出工作空间。', en: 'Planned path entered a keep-out box or left the workspace.' },
        fix: { zh: '将过渡点高度提高到 ≥ 0.11 m，越过隔板顶面。', en: 'Raise viaPointZ >= 0.11 m to clear the divider top.' },
      };
    case 'FOLLOWING_ERROR':
      return {
        cause: { zh: '指令速度超出关节力矩能力，伺服跟踪误差超限。', en: 'Commanded velocity exceeds joint torque capability; servo following error tripped.' },
        fix: { zh: '速度比例降至 ≤ 0.4。', en: 'Reduce speed scale <= 0.4.' },
      };
    case 'TORQUE_HOLD':
      return {
        cause: { zh: '瞬态冲击触发关节力矩自锁。', en: 'Dynamic shock triggered a joint torque hold.' },
        fix: { zh: '降低速度比例与直线速度，开启碰撞检测保护。', en: 'Lower speed scale and linear speed; enable collision guard.' },
      };
    case 'LEASE_BUSY':
      return {
        cause: { zh: '真机控制权被其他客户端占用。', en: 'Another client holds the arm control lease.' },
        fix: { zh: '确认对方已停止操作后，在 armd 状态栏点击「抢占控制权」。', en: 'Confirm the other client is idle, then use Preempt Lease in the armd banner.' },
      };
    case 'CONNECTION':
      return {
        cause: { zh: '无法连接 armd 服务。', en: 'Cannot reach the armd service.' },
        fix: { zh: '检查控制主机网络与 armd 进程状态后重试。', en: 'Check host network and the armd process, then retry.' },
      };
    case 'IO_READONLY':
      return {
        cause: { zh: '当前模式禁止写入设备 IO 状态。', en: 'Device IO state cannot be modified in the current mode.' },
        fix: { zh: '切换到本地沙盒仿真或允许写入 IO 的控制模式后重试。', en: 'Switch to local sandbox simulation or a writable IO mode, then retry.' },
      };
    case 'PLAN_STALE':
      return {
        cause: { zh: '当前参数配置已变更，需重新生成并执行仿真。', en: 'Configuration changed since the last run; the previous plan is stale.' },
        fix: { zh: '点击「运行测试」重新执行当前配置。', en: 'Click Run Test to re-execute with the updated configuration.' },
      };
    case 'IK_UNREACHABLE':
    case 'IK_BRANCH_FLIP':
      return {
        cause: { zh: '目标位姿超出可达空间或逆解分支跳变。', en: 'Target pose is unreachable or the IK branch flipped.' },
        fix: { zh: '降低过渡点高度或调整工件位置至臂展范围内。', en: 'Lower the via point or move the part inside arm reach.' },
      };
    case 'TIMEOUT':
      return {
        cause: { zh: '节拍超时。', en: 'Cycle exceeded the time limit.' },
        fix: { zh: '在不触发跟踪误差的前提下适度提高速度。', en: 'Raise speed moderately without triggering following error.' },
      };
    default:
      if (sceneId.includes('level4') || sceneId.includes('inspection') || sceneId.includes('template_pcb')) {
        return {
          cause: { zh: '治具驻留不足，探针接触不可靠，测试判 NG 且未分选。', en: 'Insufficient fixture dwell; unreliable probe contact failed the test and the board was not sorted.' },
          fix: { zh: '驻留时间提高到 ≥ 1.2 s，并开启 NG 双料仓分选。', en: 'Increase dwell >= 1.2s and enable NG sorting.' },
        };
      }
      if (sceneId === 'level5_policy') {
        return {
          cause: { zh: '来料漂移导致开环吸取失败。', en: 'Infeed drift broke the open-loop pick.' },
          fix: { zh: '开启 ONNX 视觉闭环策略。', en: 'Enable ONNX Policy.' },
        };
      }
      return {
        cause: { zh: '任务工序未全部完成。', en: 'Not all task stages completed.' },
        fix: { zh: '点击「应用推荐参数」后重新运行。', en: 'Click Apply Recommended and run again.' },
      };
  }
}

type Text = { zh: string; en: string };

/**
 * Fix guidance fallback per failure visual archetype when fv.fixZh/fixEn are omitted.
 */
function fixForVisual(fv: FailureVisualSpec, code: string, sceneId: string, message: string, config: JobRunConfig | undefined, getBase: () => Guidance): Text {
  switch (fv.archetype) {
    case 'crush_spill':
    case 'vacuum_leak':
    case 'tool_mismatch':
    case 'pose_offset_miss':
      return guidanceFor('NOT_HOLDING', sceneId, message, config).fix;
    case 'perception_reject':
      return guidanceFor('TASK_UNSUPPORTED', sceneId, message, config).fix;
    case 'resource_overflow':
      return guidanceFor('ION_BUDGET_EXCEEDED', sceneId, message, config).fix;
    case 'collision_impact':
      return guidanceFor('COLLISION', sceneId, message, config).fix;
    case 'keepout_violation':
      return guidanceFor('WORKSPACE_VIOLATION', sceneId, message, config).fix;
    case 'bin_contamination':
      return guidanceFor('', 'level4_inspection', message, config).fix;
    case 'servo_overload':
      return guidanceFor(code === 'TORQUE_HOLD' ? 'TORQUE_HOLD' : 'FOLLOWING_ERROR', sceneId, message, config).fix;
    case 'process_unmet':
    default:
      return getBase().fix;
  }
}

export class DiagnosticBanner {
  readonly root: HTMLElement;
  private result: EpisodeRunResult | null = null;
  private sceneId = '';
  private ctx: DiagContext = {};
  private readonly defaultOnOpenSlot?: (slot: LoadoutSlotId) => void;

  constructor(onOpenSlot?: (slot: LoadoutSlotId) => void) {
    this.defaultOnOpenSlot = onOpenSlot;
    this.root = el('section', { class: 'diag', 'data-testid': 'diagnostic-banner', role: 'alert', hidden: '' });
  }

  show(result: EpisodeRunResult | null, sceneId: string, ctx: DiagContext = {}): void {
    this.result = result;
    this.sceneId = sceneId;
    this.ctx = ctx;
    this.render();
  }

  render(): void {
    const r = this.result;
    if (!r || r.success) {
      this.root.hidden = true;
      this.root.replaceChildren();
      return;
    }
    const lang = getLang();
    const code = r.code || (r.torqueHoldOccurred ? 'TORQUE_HOLD' : r.collisionOccurred ? 'COLLISION' : 'TASK_INCOMPLETE');
    let base: Guidance | undefined;
    const getBase = (): Guidance => (base ??= guidanceFor(code, this.sceneId, r.message ?? '', this.ctx.config, r.finalIo));
    const fv = r.failureVisual;
    const cause = fv ? pick(fv.detailZh, fv.detailEn) : getBase().cause[lang];
    const fvFix = fv ? (lang === 'zh' ? fv.fixZh : fv.fixEn) : undefined;
    const fix = fv ? (fvFix || fixForVisual(fv, code, this.sceneId, r.message ?? '', this.ctx.config, getBase)[lang]) : getBase().fix[lang];
    const slots = [...(this.ctx.faultSlots ?? [])];
    const colon = lang === 'zh' ? '：' : ': ';
    this.root.hidden = false;
    this.root.replaceChildren(
      el('div', { class: 'diag-head' }, [
        el('span', { class: 'diag-title' }, [t('diagTitle')]),
        el('span', { class: 'badge badge-fail mono' }, [code]),
      ]),
      el('p', { class: 'diag-row diag-fix' }, [el('b', {}, [t('diagFix') + colon]), fix]),
    );
    if (slots.length) {
      const openSlot = this.ctx.onOpenSlot ?? this.defaultOnOpenSlot;
      const slotBtns = slots.map((slot) => {
        const btn = el('button', {
          type: 'button',
          class: 'diag-slot-btn',
          'data-testid': `diag-open-slot-${slot}`,
        }, [slotTitle(slot)]);
        btn.addEventListener('click', () => openSlot?.(slot));
        return btn;
      });
      this.root.append(el('div', { class: 'diag-row diag-slots' }, [el('b', {}, [t('diagCheckSlots') + colon]), ...slotBtns]));
    }
    this.root.append(el('p', { class: 'diag-row diag-cause' }, [el('b', {}, [t('diagCause') + colon]), cause]));
    const hasLocalizedCause =
      Boolean(fv && pick(fv.detailZh, fv.detailEn).trim()) ||
      (cause !== '任务工序未全部完成。' && !cause.includes('具体接触信息见下方引擎消息'));
    if (r.message && (lang !== 'zh' || !hasLocalizedCause)) {
      this.root.append(el('p', { class: 'diag-msg mono' }, [r.message]));
    }
  }
}
