/**
 * Failure diagnosis banner: failure code badge, root cause, and the parameter change to try.
 */

import type { EpisodeRunResult } from '../adapters/types.ts';
import { getLang, t } from '../i18n/index.ts';
import { el } from './dom.ts';

interface Guidance {
  cause: { zh: string; en: string };
  fix: { zh: string; en: string };
}

function guidanceFor(code: string, sceneId: string): Guidance {
  const coffee = sceneId.includes('coffee') || sceneId.includes('level1') || sceneId.includes('level2');
  switch (code) {
    case 'NOT_HOLDING':
      if (sceneId === 'level5_policy') {
        return {
          cause: { zh: '来料位置漂移，开环示教点偏离 PCB 中心，吸嘴未建立真空。', en: 'Infeed position drifted; the taught open-loop pick point missed the PCB centre, so suction never sealed.' },
          fix: { zh: '开启 ONNX 视觉闭环策略，由俯视相机修正吸取位置。', en: 'Enable ONNX Policy so the overhead camera corrects the pick position.' },
        };
      }
      return coffee
        ? {
            cause: { zh: '标准窄爪与 48mm 纸杯接触面积不足，转移中滑脱。', en: 'Narrow jaws have too little contact area on the 48 mm paper cup; it slipped in transit.' },
            fix: { zh: '切换为宽硅胶夹爪 (Wide Silicone Gripper)。', en: 'Switch to Wide Silicone Gripper.' },
          }
        : {
            cause: { zh: '工件未被抓住或搬运中脱落。', en: 'Workpiece was not grasped or dropped in transit.' },
            fix: { zh: '确认末端工具与工件匹配：PCB 用真空吸嘴，纸杯用宽硅胶夹爪。', en: 'Match the tool to the part: vacuum suction for PCBs, wide silicone gripper for cups.' },
          };
    case 'COLLISION':
      if (sceneId === 'level2_speed') {
        return {
          cause: { zh: '高速直线穿越咖啡机立柱，发生硬碰撞。', en: 'High-speed straight transit crossed the espresso column and hit it.' },
          fix: { zh: '速度比例降至 ≤ 0.4、直线速度 ≤ 0.05 m/s，并开启禁入区与碰撞检测保护。', en: 'Reduce speed scale <= 0.4 and linear speed <= 0.05 m/s; enable keep-out zones and collision guard.' },
        };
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
      if (sceneId.includes('level4') || sceneId.includes('pcb')) {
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

export class DiagnosticBanner {
  readonly root: HTMLElement;
  private result: EpisodeRunResult | null = null;
  private sceneId = '';

  constructor() {
    this.root = el('section', { class: 'diag', 'data-testid': 'diagnostic-banner', role: 'alert', hidden: '' });
  }

  show(result: EpisodeRunResult | null, sceneId: string): void {
    this.result = result;
    this.sceneId = sceneId;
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
    const g = guidanceFor(code, this.sceneId);
    const colon = lang === 'zh' ? '：' : ': ';
    this.root.hidden = false;
    this.root.replaceChildren(
      el('div', { class: 'diag-head' }, [
        el('span', { class: 'badge badge-fail mono' }, [code]),
        el('span', { class: 'diag-title' }, [t('diagTitle')]),
      ]),
      el('p', { class: 'diag-row' }, [el('b', {}, [t('diagCause') + colon]), g.cause[lang]]),
      el('p', { class: 'diag-row' }, [el('b', {}, [t('diagFix') + colon]), g.fix[lang]]),
    );
    if (r.message) this.root.append(el('p', { class: 'diag-msg mono' }, [r.message]));
  }
}
