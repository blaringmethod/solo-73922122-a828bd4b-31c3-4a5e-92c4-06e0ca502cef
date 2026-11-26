/**
 * 内置自检：用虚拟时钟 + MockOutput 完整“试奏”以下场景——
 * 1. 基础等距网格与拍数；
 * 2. 提前 ≥100ms 提交，下一小节即换；
 * 3. 恰好 100ms 边界；不足 100ms 推迟一小节；
 * 4. 同一小节多组改动，最后提交者胜；
 * 5. 静音 / 解除静音的相位连续性，另一声部不受影响；
 * 6. 停止后无残留声音；
 * 7. 卡顿恢复：主线程停摆（时钟前跳）后沿用原时间轴续拍 —— 小节号 / 拍点
 *    对齐当前位置，错过的拍跳过，未静音声部从原定下一拍接上，每拍只响一次；
 * 8. 跨过卡顿的已提交换拍照原定小节生效；恢复后提交仍按原时间轴的
 *    下一小节首拍判断 100ms 余量；
 * 9. 确定性随机“乱序操作”模糊校验：任意时刻提交 / 静音 / 时钟前跳，
 *    最终有效排程必须与独立预言机计算的网格完全一致，
 *    且不存在重复拍、被取消的未来拍不会鸣响。
 *
 * 该文件不依赖 DOM / Vitest，因此可同时被 vitest 与浏览器自检页引用。
 */

import { PolyrhythmEngine, type SubmitResult } from './engine';
import { MockOutput, type MockHit } from './mockOutput';
import type { Pattern, VoiceId } from './pattern';

export interface CheckResult {
  name: string;
  ok: boolean;
  detail: string;
}

const EPS = 1e-7;

function assert(cond: unknown, message: string): asserts cond {
  if (!cond) throw new Error(message);
}

function approx(a: number, b: number, eps = 1e-6): boolean {
  return Math.abs(a - b) <= eps;
}

class Harness {
  readonly out = new MockOutput();
  readonly engine = new PolyrhythmEngine(this.out, { autoTick: false, startDelay: 0.1 });
  /** 每次提交的返回，作为独立预言机的输入。 */
  readonly submits: SubmitResult[] = [];
  /** 每个已到达时刻的 hit 的结果。 */
  readonly outcomes = new Map<number, { sounded: boolean; audible: boolean }>();
  private readonly step = 0.005;

  start(p: Pattern): void {
    this.engine.start(p);
  }

  /** 以 5ms 小步推进虚拟时钟并驱动 sync / 记录鸣响结果。 */
  advanceTo(target: number): void {
    // 允许从当前时刻直接跳到更大的目标；始终小步走。
    let guard = 0;
    while (this.out.t < target - 1e-12) {
      const next = this.out.t + this.step;
      if (next >= target - 1e-12) {
        this.out.t = target; // 末步直接落到精确目标，避免 toFixed 向下取整卡死
      } else {
        this.out.t = Number(next.toFixed(6));
      }
      this.engine.sync();
      this.collect();
      if (++guard > 1_000_000) throw new Error('advanceTo guard overflow');
    }
  }

  /**
   * 模拟主线程卡顿：时钟一次性前跳到 target（期间不 sync，预排拍声照常播完），
   * 页面恢复后才补一次 sync —— 与浏览器里 setInterval / rAF 恢复触发的路径一致。
   */
  jumpTo(target: number): void {
    assert(target >= this.out.t, 'jumpTo 只能向前');
    this.out.t = target;
    this.engine.sync();
    this.collect();
  }

  submit(p: Pattern): SubmitResult {
    const r = this.engine.submit(p);
    assert(r !== null, '播放中 submit 不应返回 null');
    this.submits.push(r);
    return r;
  }

  mute(voice: VoiceId, m: boolean): void {
    this.engine.setMuted(voice, m);
  }

  stop(): void {
    this.engine.stop();
  }

  /** 标记所有“时刻已到”的 hit 是否会鸣响 / 是否可闻。 */
  private collect(): void {
    for (const h of this.out.hits) {
      if (this.outcomes.has(h.id)) continue;
      if (h.time <= this.out.t + 1e-9) {
        if (h.cancelled) {
          this.outcomes.set(h.id, { sounded: false, audible: false });
        } else {
          this.outcomes.set(h.id, { sounded: true, audible: !this.out.muted[h.voice] });
        }
      }
    }
  }

  /** 强制把剩余未到达的 hit 也结算一次（用于停止后的断言）。 */
  settleAll(): void {
    this.out.t = Math.max(this.out.t, ...this.out.hits.map((h) => h.time)) + 1;
    this.collect();
  }

  hitsOfBar(barIndex: number, voice?: VoiceId): MockHit[] {
    return this.out.hits.filter(
      (h) => h.barIndex === barIndex && (voice === undefined || h.voice === voice),
    );
  }

  activeHitsOfBar(barIndex: number, voice: VoiceId): MockHit[] {
    return this.out
      .activeHits()
      .filter((h) => h.barIndex === barIndex && h.voice === voice)
      .sort((a, b) => a.time - b.time);
  }
}

// ---- 断言辅助 ---------------------------------------------------------

function expectGrid(
  h: Harness,
  barIndex: number,
  barStart: number,
  duration: number,
  counts: [number, number],
): void {
  ([0, 1] as VoiceId[]).forEach((voice) => {
    const actual = h.activeHitsOfBar(barIndex, voice);
    const n = counts[voice];
    assert(
      actual.length === n,
      `bar ${barIndex} voice ${voice}: 期望 ${n} 个有效拍，实际 ${actual.length}（共排程 ${h.hitsOfBar(barIndex, voice).length}）`,
    );
    const step = duration / n;
    actual.forEach((hit, j) => {
      const expectedTime = barStart + j * step;
      assert(
        approx(hit.time, expectedTime, 1e-6),
        `bar ${barIndex} v${voice} #${j}: 时间 ${hit.time.toFixed(6)} != ${expectedTime.toFixed(6)}`,
      );
      assert(hit.beatIndex === j, `bar ${barIndex} v${voice}: beatIndex 顺序错误`);
      assert(hit.accent === (j === 0), `bar ${barIndex} v${voice}: 重音标记错误`);
    });
  });
}

// ---- 场景 -------------------------------------------------------------

function checkBasicGrid(): void {
  const h = new Harness();
  h.start({ barDuration: 2, beats: [3, 2] });
  h.advanceTo(4.15); // bar0 [0.1,2.1), bar1 [2.1,4.1), 进入 bar2

  expectGrid(h, 0, 0.1, 2, [3, 2]);
  expectGrid(h, 1, 2.1, 2, [3, 2]);

  // 具体时间抽查。
  const a0 = h.activeHitsOfBar(0, 0).map((x) => x.time);
  assert(approx(a0[1], 0.1 + 2 / 3), 'A 第二拍应为 2/3 等分点');
  const b0 = h.activeHitsOfBar(0, 1).map((x) => x.time);
  assert(approx(b0[1], 1.1), 'B 第二拍应在小节中点');
}

function checkEarlyChange(): void {
  const h = new Harness();
  h.start({ barDuration: 2, beats: [2, 2] });
  h.advanceTo(0.5);

  const r = h.submit({ barDuration: 1, beats: [5, 4] });
  assert(!r.deferred, 'lead=1.6s 不应推迟');
  assert(r.targetBarIndex === 1, '应定在 bar1');

  h.advanceTo(5.2);

  // bar0 保持旧参数。
  expectGrid(h, 0, 0.1, 2, [2, 2]);
  // bar1 首拍时刻不变（2.1），换成 5:4 / 1s。
  expectGrid(h, 1, 2.1, 1, [5, 4]);
  // 新参数长期保持：bar2 start=3.1。
  expectGrid(h, 2, 3.1, 1, [5, 4]);
  expectGrid(h, 3, 4.1, 1, [5, 4]);

  assertNoDuplicateActive(h);
  assertCancelledFuturesNeverSound(h);
}

function checkLeadBoundaryExact100ms(): void {
  // 恰好 100ms：必须可以从下一小节换。
  const h = new Harness();
  h.start({ barDuration: 2, beats: [2, 2] }); // next start = 2.1
  h.out.t = 2.0; // lead = 0.100 整
  h.engine.sync();
  const r = h.submit({ barDuration: 1.5, beats: [3, 5] });
  assert(!r.deferred, `lead=${r.leadToNext} 恰好 100ms 应允许下一小节换`);
  assert(r.targetBarIndex === 1, '应定在 bar1');
  h.advanceTo(4.0);
  expectGrid(h, 1, 2.1, 1.5, [3, 5]);

  // 差 5ms：必须推迟。
  const h2 = new Harness();
  h2.start({ barDuration: 2, beats: [2, 2] });
  h2.out.t = 2.005; // lead = 0.095
  h2.engine.sync();
  const r2 = h2.submit({ barDuration: 1.5, beats: [3, 5] });
  assert(r2.deferred, 'lead=95ms 应推迟到下下小节');
  assert(r2.targetBarIndex === 2, '应定在 bar2');
  h2.advanceTo(6);
  expectGrid(h2, 1, 2.1, 2, [2, 2]); // bar1 旧
  expectGrid(h2, 2, 4.1, 1.5, [3, 5]); // bar2 新（2.1 + 2.0）
}

function checkLateChange(): void {
  const h = new Harness();
  h.start({ barDuration: 1, beats: [2, 2] }); // bar1 start 1.1, bar2 2.1
  h.out.t = 1.02; // lead 0.08 < 0.1
  h.engine.sync();

  const r = h.submit({ barDuration: 1, beats: [5, 5] });
  assert(r.deferred, '80ms 应推迟');
  assert(r.targetBarIndex === 2, '应定在 bar2');

  h.advanceTo(3.3);
  expectGrid(h, 1, 1.1, 1, [2, 2]);
  expectGrid(h, 2, 2.1, 1, [5, 5]);

  // bar1 的任何拍都不应被取消。
  const bar1Cancelled = h.hitsOfBar(1).filter((x) => x.cancelled);
  assert(bar1Cancelled.length === 0, '来不及换的下一小节不应被动到');
}

function checkLastWriteWinsSameBar(): void {
  // 同一 bar1，提前窗口内连提两组 -> 最后一组生效。
  const h = new Harness();
  h.start({ barDuration: 2, beats: [2, 2] });
  h.advanceTo(0.5);
  const r1 = h.submit({ barDuration: 2, beats: [5, 5] });
  h.advanceTo(0.6);
  const r2 = h.submit({ barDuration: 3, beats: [4, 3] });
  assert(r1.targetBarIndex === 1 && r2.targetBarIndex === 1, '两组都应定在 bar1');

  h.advanceTo(6);
  expectGrid(h, 1, 2.1, 3, [4, 3]);
  assert(h.hitsOfBar(1, 0).some((x) => x.cancelled), '第一组的旧排程应被取消');
  assertNoDuplicateActive(h);

  // 临界后的“晚窗口”内连提两组，同定 bar2，仍最后一组胜。
  const h2 = new Harness();
  h2.start({ barDuration: 1, beats: [2, 2] });
  h2.out.t = 1.02;
  const a = h2.submit({ barDuration: 1, beats: [5, 2] });
  h2.out.t = 1.05;
  const b = h2.submit({ barDuration: 2.5, beats: [3, 5] });
  assert(a.targetBarIndex === 2 && b.targetBarIndex === 2, '两组都应定在 bar2');
  h2.advanceTo(6);
  expectGrid(h2, 1, 1.1, 1, [2, 2]);
  expectGrid(h2, 2, 2.1, 2.5, [3, 5]);
  assertNoDuplicateActive(h2);
}

function checkMuteContinuity(): void {
  const h = new Harness();
  h.start({ barDuration: 2, beats: [4, 3] });
  // A: 0.1, 0.6, 1.1, 1.6, 2.1 ...  B: 0.1, 0.7667, 1.4333 ...
  h.advanceTo(0.8);
  h.mute(0, true);
  h.advanceTo(1.3);
  h.mute(0, false);
  h.advanceTo(4.2);

  assert(h.out.muted[0] === false, '结束时 A 应为解除状态');
  // start() 会先同步一次初始静音状态，因此只检查脚本产生的最后两次变更。
  const muteEvt = h.out.muteEvents.filter((e) => e.voice === 0).slice(-2);
  assert(muteEvt.length === 2, `应有一次静音 + 一次解除，实际尾部事件 ${muteEvt.length}`);
  assert(approx(muteEvt[0].at, 0.8) && muteEvt[0].muted === true, '静音时刻错误');
  assert(approx(muteEvt[1].at, 1.3) && muteEvt[1].muted === false, '解除时刻错误');

  // A 声部所有“有效且到达”的拍（含静音期）必须是不间断的 0.5s 等距网格。
  const aHeardTimes = h.out.hits
    .filter((x) => x.voice === 0 && !x.cancelled && x.time <= 4.2 + EPS)
    .map((x) => x.time)
    .sort((p, q) => p - q);
  assert(aHeardTimes.length >= 8, `A 排程拍数过少: ${aHeardTimes.length}`);
  for (let i = 1; i < aHeardTimes.length; i++) {
    assert(
      approx(aHeardTimes[i] - aHeardTimes[i - 1], 0.5, 1e-6),
      `静音破坏了 A 的相位连续性: 间隔 ${aHeardTimes[i] - aHeardTimes[i - 1]}`,
    );
  }

  // 1.1 那一拍正好落在静音窗 [0.8,1.3]：排程仍在，但不可闻；
  // 0.6（静音前）与 1.6（解除后）必须可闻。
  const audibleA = h.out.hits
    .filter((x) => {
      const o = h.outcomes.get(x.id);
      return o?.sounded && o.audible;
    })
    .map((x) => Number(x.time.toFixed(3)));
  assert(audibleA.includes(0.6), '静音前的 0.6 拍应可闻');
  assert(!audibleA.includes(1.1), '静音中的 1.1 拍不应可闻');
  assert(audibleA.includes(1.6), '解除后的 1.6 拍应立刻接上');

  // B 从未静音：所有到达的有效拍都可闻，且数量等于网格拍数（2 小节 *3 附近）。
  const bAudible = h.out.hits.filter((x) => {
    const o = h.outcomes.get(x.id);
    return x.voice === 1 && o?.sounded && o.audible;
  });
  const bSounded = h.out.hits.filter((x) => {
    const o = h.outcomes.get(x.id);
    return x.voice === 1 && o?.sounded;
  });
  assert(bAudible.length === bSounded.length && bAudible.length >= 6, 'B 声部应全程照常鸣响');
}

function checkStopCancelsFuture(): void {
  const h = new Harness();
  h.start({ barDuration: 2, beats: [4, 4] });
  h.advanceTo(0.45);
  h.stop();
  assert(!h.engine.isRunning(), 'stop 后 running 应为 false');
  assert(h.out.silenceCount === 1, 'stop 应调用 silenceTransport');

  // 引擎取消了所有仍持有令牌的排程（包括整小节预排）。
  const remaining = h.out.activeHits();
  assert(remaining.length === 0, `停止后不应残留有效排程，剩余 ${remaining.length}`);
}

// ---- 卡顿恢复 ---------------------------------------------------------

function checkFreezeRecoveryKeepsTimeline(): void {
  const h = new Harness();
  h.start({ barDuration: 1, beats: [3, 2] }); // bar0 @0.1，每小节 1s
  h.advanceTo(1.35); // 正常播进 bar1

  // 卡顿约 6 秒：预排的 bar1..bar3 全部播完，恢复时已在原时间轴的 bar7 中段。
  const hitsBefore = h.out.hits.length;
  const recoveriesBefore = h.engine.gapRecoveries;
  assert(recoveriesBefore === 0, '正常播放不应触发重建');
  h.jumpTo(7.45);
  assert(h.engine.gapRecoveries === recoveriesBefore + 1, '预排耗尽后恢复应触发一次时间轴重建');

  // 小节号 / 拍点高亮直接对齐原时间轴上的当前位置，而不是另起首拍。
  const view = h.engine.getView();
  assert(view !== null, '恢复后应能取到视图');
  assert(view.currentBarIndex === 7, `恢复后应落在原时间轴的 bar7，实际 bar${view.currentBarIndex}`);
  assert(approx(view.barStart, 7.1), `bar7 首拍应仍是 7.1，实际 ${view.barStart}`);
  // A 声部 3 拍：7.1 / 7.4333 / 7.7667；now=7.45 → 高亮第 2 拍（index 1）。
  assert(view.activeBeat[0] === 1, `A 高亮应对齐当前位置（第 2 拍），实际 ${view.activeBeat[0]}`);

  // 错过的拍跳过：bar7 的 A 只补排 7.7667，B 只补排 7.6；7.1 / 7.4333 不补、不重响。
  const a7 = h.activeHitsOfBar(7, 0).map((x) => x.time);
  assert(a7.length === 1 && approx(a7[0], 7.1 + 2 / 3), `bar7 A 应只补排下一拍，实际 ${a7}`);
  const b7 = h.activeHitsOfBar(7, 1).map((x) => x.time);
  assert(b7.length === 1 && approx(b7[0], 7.6), `bar7 B 应只补排下一拍，实际 ${b7}`);

  // 完全错过的小节（bar4..bar6）一拍都不补。
  for (const i of [4, 5, 6]) {
    assert(h.hitsOfBar(i).length === 0, `bar${i} 已整体错过，不应补排任何拍`);
  }
  // 恢复后新排的拍全部不早于恢复时刻。
  const late = h.out.hits.slice(hitsBefore).filter((x) => x.time < 7.45 - EPS);
  assert(late.length === 0, `恢复后不应补排已错过的拍: ${late.map((x) => x.time)}`);

  // 后续小节回到原网格完整排程。
  h.advanceTo(9.6);
  expectGrid(h, 8, 8.1, 1, [3, 2]);
  expectGrid(h, 9, 9.1, 1, [3, 2]);

  // 每拍只响一次：恢复前已响的拍与恢复后补排的拍互不重叠。
  assertNoDuplicateActive(h);
  const sounded = new Set<string>();
  for (const hit of h.out.hits) {
    const o = h.outcomes.get(hit.id);
    if (!o?.sounded) continue;
    const key = `${hit.voice}@${hit.time.toFixed(6)}`;
    assert(!sounded.has(key), `同一拍响了两次: ${key}`);
    sounded.add(key);
  }
}

function checkFreezeRecoveryKeepsCommittedChange(): void {
  const h = new Harness();
  h.start({ barDuration: 2, beats: [2, 2] }); // bar0 @0.1
  h.advanceTo(0.5);
  const r = h.submit({ barDuration: 1, beats: [5, 4] }); // lead 1.6s → 定在 bar1
  assert(r.targetBarIndex === 1, '提交应定在 bar1');

  // 卡顿跨过换拍点：bar1..bar3 在停摆期间按新参数播完，恢复时已在 bar4 中段。
  // 原时间轴：bar0 [0.1,2.1) 2s；bar1 起 1s 小节 → bar4 @5.1。
  h.jumpTo(5.32);

  const view = h.engine.getView();
  assert(view !== null && view.currentBarIndex === 4, `恢复后应在 bar4，实际 ${view?.currentBarIndex}`);
  assert(approx(view.barStart, 5.1), `bar4 首拍应仍是 5.1，实际 ${view.barStart}`);
  assert(
    view.pattern.barDuration === 1 && view.pattern.beats[0] === 5 && view.pattern.beats[1] === 4,
    '卡顿前提交的换拍应在原定小节生效并延续到当前',
  );

  // bar1 的拍在卡顿期间已按新参数（5:4 / 1s）在原定时刻响过 —— 换拍没有因卡顿丢失。
  expectGrid(h, 1, 2.1, 1, [5, 4]);

  // bar4 当前小节：A 拍 5.1/5.3/5.5/5.7/5.9，恢复于 5.32 → 只补排 5.5/5.7/5.9。
  const a4 = h.activeHitsOfBar(4, 0).map((x) => x.time);
  assert(a4.length === 3 && approx(a4[0], 5.5) && approx(a4[2], 5.9), `bar4 A 应只补排未播拍，实际 ${a4}`);
  const b4 = h.activeHitsOfBar(4, 1).map((x) => x.time);
  assert(b4.length === 3 && approx(b4[0], 5.35) && approx(b4[2], 5.85), `bar4 B 应只补排未播拍，实际 ${b4}`);

  h.advanceTo(8.2);
  expectGrid(h, 5, 6.1, 1, [5, 4]);
  expectGrid(h, 6, 7.1, 1, [5, 4]);
  assertNoDuplicateActive(h);
  assertCancelledFuturesNeverSound(h);
}

function checkSubmitAfterFreezeUsesOriginalTimeline(): void {
  // 恢复后提交：100ms 余量必须按原时间轴的下一小节首拍判断。
  const h = new Harness();
  h.start({ barDuration: 2, beats: [2, 2] }); // bar0 @0.1 → bar3 [6.1,8.1)，bar4 @8.1
  h.advanceTo(0.3);
  h.jumpTo(8.0); // 恢复到 bar3 内，距原时间轴 bar4 首拍恰好 100ms
  const r = h.submit({ barDuration: 1.5, beats: [4, 3] });
  assert(!r.deferred, `余量恰好 100ms 应可换，实际 lead=${r.leadToNext}`);
  assert(r.targetBarIndex === 4, `应定在原时间轴的 bar4，实际 bar${r.targetBarIndex}`);
  h.advanceTo(11.2);
  expectGrid(h, 4, 8.1, 1.5, [4, 3]); // 首拍时刻仍是原网格的 8.1
  expectGrid(h, 5, 9.6, 1.5,  [4, 3]);
  assertNoDuplicateActive(h);

  // 95ms 情形：恢复到距下一首拍 95ms，应再等一小节。
  const h2 = new Harness();
  h2.start({ barDuration: 2, beats: [2, 2] });
  h2.advanceTo(0.3);
  h2.jumpTo(8.005); // lead 0.095 < 0.1
  const r2 = h2.submit({ barDuration: 1.5, beats: [4, 3] });
  assert(r2.deferred, '95ms 应推迟到下下小节');
  assert(r2.targetBarIndex === 5, `应定在 bar5，实际 ${r2.targetBarIndex}`);
  h2.advanceTo(13.2);
  expectGrid(h2, 4, 8.1, 2, [2, 2]); // bar4 保持旧参数
  expectGrid(h2, 5, 10.1, 1.5, [4, 3]); // bar5 换新，首拍仍在原网格
  assertNoDuplicateActive(h2);
  assertCancelledFuturesNeverSound(h2);
}

function checkFreezeRecoveryMuteResume(): void {
  const h = new Harness();
  h.start({ barDuration: 1, beats: [4, 2] }); // bar0 @0.1，A 每 0.25s 一拍
  h.advanceTo(0.4);
  h.mute(0, true);

  // 卡顿 5 秒，恢复时 A 仍在静音：排程应照常补上（相位不中断），只是不可闻。
  h.jumpTo(5.5); // bar5 [5.1,6.1)
  const view = h.engine.getView();
  assert(view !== null && view.currentBarIndex === 5, `恢复后应在 bar5，实际 ${view?.currentBarIndex}`);

  // A 在 bar5 的拍 5.1/5.35/5.6/5.85：恢复于 5.5 → 补排 5.6/5.85（静音但仍排程）。
  const a5 = h.activeHitsOfBar(5, 0).map((x) => x.time);
  assert(a5.length === 2 && approx(a5[0], 5.6) && approx(a5[1], 5.85), `静音中 A 的未来拍应照常补排，实际 ${a5}`);

  // 恢复后解除静音：A 从原定的下一拍（5.6）接上，且可闻。
  h.mute(0, false);
  h.advanceTo(6.3);
  const audibleA = h.out.hits
    .filter((x) => {
      const o = h.outcomes.get(x.id);
      return x.voice === 0 && o?.sounded && o.audible;
    })
    .map((x) => Number(x.time.toFixed(2)));
  assert(audibleA.includes(5.6), '解除静音后 A 应接回原定的 5.6 拍');
  assert(
    !audibleA.some((t) => t > 0.4 + EPS && t < 5.5),
    '静音 / 卡顿期间 A 不应有可闻拍',
  );

  // B 全程未静音：卡顿前已排程的拍响过，恢复后从原定下一拍（5.6）接上。
  const audibleB = h.out.hits
    .filter((x) => {
      const o = h.outcomes.get(x.id);
      return x.voice === 1 && o?.sounded && o.audible;
    })
    .map((x) => x.time);
  assert(audibleB.some((t) => approx(t, 5.6)), 'B 应从原定的 5.6 拍接上');
  assertNoDuplicateActive(h);
}

// ---- 公共不变量 -------------------------------------------------------

/**
 * 卡顿落点小节的网格核对：有效拍必须恰好等于网格上“不早于恢复时刻”的拍
 * （恢复点之前的拍已错过，既不应补排也不应重响）。
 */
function expectGridAfter(
  h: Harness,
  barIndex: number,
  barStart: number,
  duration: number,
  counts: [number, number],
  notBefore: number,
): void {
  ([0, 1] as VoiceId[]).forEach((voice) => {
    const n = counts[voice];
    const step = duration / n;
    const expected: number[] = [];
    for (let j = 0; j < n; j++) {
      const t = barStart + j * step;
      if (t >= notBefore - 1e-6) expected.push(t);
    }
    const actual = h.activeHitsOfBar(barIndex, voice).map((x) => x.time);
    assert(
      actual.length === expected.length &&
        actual.every((t, k) => approx(t, expected[k], 1e-6)),
      `bar ${barIndex} voice ${voice}: 恢复后拍点应为 [${expected
        .map((x) => x.toFixed(3))
        .join(', ')}]，实际 [${actual.map((x) => x.toFixed(3)).join(', ')}]`,
    );
  });
}

function assertNoDuplicateActive(h: Harness): void {
  const seen = new Set<string>();
  for (const hit of h.out.activeHits()) {
    const key = `${hit.voice}@${hit.time.toFixed(7)}`;
    assert(!seen.has(key), `出现重复拍: voice${hit.voice} time=${hit.time}`);
    seen.add(key);
  }
}

function assertCancelledFuturesNeverSound(h: Harness): void {
  for (const hit of h.out.hits) {
    if (hit.cancelled && hit.cancelledAt !== null && hit.time > hit.cancelledAt + EPS) {
      const o = h.outcomes.get(hit.id);
      assert(
        !o || o.sounded === false,
        `被取消的未来拍竟然鸣响了: bar${hit.barIndex} v${hit.voice} t=${hit.time}`,
      );
    }
  }
}

// ---- 确定性随机模糊测试 -----------------------------------------------

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomPattern(rand: () => number): Pattern {
  const dur = 1 + Math.floor(rand() * 31) / 10; // 1.0 .. 4.0 step .1
  return {
    barDuration: Math.round(dur * 10) / 10,
    beats: [2 + Math.floor(rand() * 4), 2 + Math.floor(rand() * 4)],
  };
}

function checkFuzz(seed: number): void {
  const rand = mulberry32(seed);
  const h = new Harness();
  const initial = randomPattern(rand);
  h.start(initial);

  // 随机脚本：在 ~26 虚拟秒内随机推进、提交、静音切换、时钟前跳（卡顿）。
  let t = 0;
  const horizon = 26;
  /** 触发了时间轴重建的卡顿落点时刻（恢复点）。 */
  const gapLandings: number[] = [];
  while (t < horizon) {
    const dt = 0.04 + rand() * 0.9;
    t = Math.min(horizon, t + dt);
    h.advanceTo(t);

    const roll = rand();
    if (roll < 0.5) {
      h.submit(randomPattern(rand));
    } else if (roll < 0.62) {
      const voice = (rand() < 0.5 ? 0 : 1) as VoiceId;
      h.mute(voice, !h.engine.muted[voice]);
    } else if (roll < 0.7) {
      // 模拟主线程卡顿：时钟直接前跳（期间不 sync）。普通跳可能仍有预排剩余；
      // 深跳超过 3 个最长小节（12s），必然耗尽全部预排、触发时间轴重建。
      const span = rand() < 0.5 ? 2.5 + rand() * 6 : 12.5 + rand() * 3.5;
      const before = h.engine.gapRecoveries;
      t = Math.min(horizon, t + span);
      h.jumpTo(t);
      if (h.engine.gapRecoveries > before) gapLandings.push(t);
    }
  }
  h.advanceTo(horizon + 0.3);

  // ---- 独立预言机：根据每次 submit 的返回重建 commits ----
  const commits = new Map<number, Pattern>();
  commits.set(0, initial);
  for (const r of h.submits) commits.set(r.targetBarIndex, r.pattern);

  const effective = (i: number): Pattern => {
    if (commits.has(i)) return commits.get(i)!;
    let j = i - 1;
    while (j >= 0 && !commits.has(j)) j--;
    const p = commits.get(j);
    assert(p, `预言机找不到 bar ${i} 的生效 Pattern`);
    return p;
  };

  const barIndices = [...new Set(h.out.hits.map((x) => x.barIndex))].sort((a, b) => a - b);
  const maxBar = barIndices[barIndices.length - 1] ?? 0;
  const starts = new Map<number, number>();
  let cursor = 0.1;
  for (let i = 0; i <= maxBar; i++) {
    starts.set(i, cursor);
    cursor += effective(i).barDuration;
  }

  // 卡顿落点小节：恢复时刻之前的拍被跳过，该小节只核对恢复点之后的拍。
  const landingBars = new Map<number, number>();
  for (const land of gapLandings) {
    for (let i = 0; i <= maxBar; i++) {
      const s = starts.get(i)!;
      if (s <= land && land < s + effective(i).barDuration) {
        landingBars.set(i, land);
        break;
      }
    }
  }

  for (const i of barIndices) {
    const p = effective(i);
    const start = starts.get(i);
    assert(start !== undefined, `预言机缺少 bar ${i} 起点`);
    const land = landingBars.get(i);
    if (land === undefined) {
      expectGrid(h, i, start, p.barDuration, p.beats);
    } else {
      expectGridAfter(h, i, start, p.barDuration, p.beats, land);
    }
  }

  assertNoDuplicateActive(h);
  assertCancelledFuturesNeverSound(h);
}

// ---- 运行全部 ---------------------------------------------------------

export function runSelfChecks(): CheckResult[] {
  const syncCases: Array<[string, () => void]> = [
    ['基础网格：2s 小节 3:2 拍点精确', checkBasicGrid],
    ['提前提交：下一小节即换且旧排程取消', checkEarlyChange],
    ['临界 100ms：恰好可换 / 95ms 推迟', checkLeadBoundaryExact100ms],
    ['不足 100ms：再等一小节', checkLateChange],
    ['同小节多组改动：最后提交者胜', checkLastWriteWinsSameBar],
    ['静音连续性：相位不停、解除接原拍、B 照常', checkMuteContinuity],
    ['停止：取消全部未响排程并静音总线', checkStopCancelsFuture],
    ['卡顿恢复：沿用原时间轴，小节号 / 拍点对齐，错过的拍跳过', checkFreezeRecoveryKeepsTimeline],
    ['卡顿恢复：跨过卡顿的已提交换拍照原定小节生效', checkFreezeRecoveryKeepsCommittedChange],
    ['卡顿恢复后提交：仍按原时间轴下一小节首拍判断 100ms', checkSubmitAfterFreezeUsesOriginalTimeline],
    ['卡顿恢复：静音声部相位不中断，解除后接原定下一拍', checkFreezeRecoveryMuteResume],
  ];

  const results: CheckResult[] = syncCases.map(([name, fn]) => {
    try {
      fn();
      return { name, ok: true, detail: '通过' };
    } catch (e) {
      return {
        name,
        ok: false,
        detail: e instanceof Error ? (e.stack ?? e.message) : String(e),
      };
    }
  });

  // 多个随机种子的模糊场景。
  for (const seed of [1, 7, 42, 1234, 2026]) {
    const name = `随机操作模糊校验 seed=${seed}`;
    try {
      checkFuzz(seed);
      results.push({ name, ok: true, detail: '通过' });
    } catch (e) {
      results.push({
        name,
        ok: false,
        detail: e instanceof Error ? (e.stack ?? e.message) : String(e),
      });
    }
  }

  return results;
}

export function allChecksPass(): boolean {
  return runSelfChecks().every((r) => r.ok);
}
