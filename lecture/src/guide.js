// What each control does, and example settings for a demonstration.
// Key: section id, then "/tab index". how: [control, what it does]. cases: t = button, say = what to point out,
// set = [selector, value]: a number for a slider, true/false for a switch, the n-th button of a group,
// a list for a group of on/off buttons (exactly those on), or { event: detail } for a figure with its own cases.
export default {
  result: {
    how: [['The bars', 'Click one to read what changed at this stage.']],
    cases: [
      { t: 'where we started', set: [['#progress-chart', 0]], say: '16 training tools: more than two out of five pushes fail.' },
      { t: 'the biggest jump', set: [['#progress-chart', 1]], say: '17 points, only from practising with more different tools.' },
      { t: 'where we ended', set: [['#progress-chart', 3]], say: 'Only about one push in ten still fails, with tools it has never held.' },
    ],
  },
  'd-base/0': {
    how: [['How far the disk strays', 'The largest distance between the disk and the line during one push.'], ['Path', 'Switches between a straight and a curved line. The rule is the same.']],
    cases: [
      { t: 'a clean push', set: [['#xt', 1.2], ['#rule-path', 1]], say: 'The trail stays inside the band: success.' },
      { t: 'just inside', set: [['#xt', 2.5], ['#rule-path', 1]], say: 'Exactly 2.5 cm still counts.' },
      { t: 'a near miss', set: [['#xt', 2.6], ['#rule-path', 1]], say: 'One millimetre more, and the whole push is a failure, even though the disk arrives.' },
      { t: 'far off', set: [['#xt', 4.5], ['#rule-path', 0]], say: 'A clear failure, on a straight path as well.' },
    ],
  },
  'd-three/0': {
    how: [['Push with', 'Chooses which tools the three robots have to use.']],
    cases: [
      { t: 'tools they know', set: [['#three-sets', 0]], say: 'The shape list looks like the winner: 82 %.' },
      { t: 'new tools', set: [['#three-sets', 1]], say: 'Now memory is ahead with 54 %. The list loses almost half of its success.' },
      { t: 'new head types', set: [['#three-sets', 2]], say: 'The list falls to 18 %, next to 14 % for knowing nothing.' },
    ],
  },
  'd-three/1': {
    how: [['Tool', 'Chooses one tool. The picture shows it, the bars show how each robot does with it.']],
    cases: [
      { t: 'feeling wins', set: [['#three-tools', 1]], say: 'The tip is right below the wrist, so touching the disk tells everything. You will see this tool in the next video.' },
      { t: 'knowing wins', set: [['#three-tools', 2]], say: 'The tip is far to the side. Whoever does not know where it is misses the disk. This is the second video.' },
      { t: 'nobody can do it', set: [['#three-tools', 3]], say: 'Longer than anything in training. This weakness stays with us until step 06.' },
    ],
  },
  'd-three/2': {
    how: [['Switch', 'Adds the result with hammers and hooks below the result with the training tools.']],
    cases: [
      { t: 'before', set: [['#gap-switch', false]], say: 'With the training tools the shape list is 10 points ahead.' },
      { t: 'after', set: [['#gap-switch', true]], say: 'With new head types memory loses 32 points, the shape list 64.' },
    ],
  },
  'd-pointnet/0': {
    how: [['Shuffle the list', 'Puts the five dots in another order.'], ['Move one dot', 'Gives one random dot new values.'], ['Bottom row', 'The summary: the largest value of each column.']],
    cases: [
      { t: 'another order', set: [['#pn-chart', { case: 'order' }]], say: 'The rows swap places, the bottom row does not move.' },
      { t: 'a dot that matters', set: [['#pn-chart', { case: 'matters' }]], say: 'Dot D had the largest first value. When it moves, the summary changes.' },
      { t: 'a dot that does not', set: [['#pn-chart', { case: 'ignored' }]], say: 'Dot E never had a largest value. It moves, the summary stays.' },
    ],
  },
  'd-pointnet/1': {
    how: [['Push with', 'Chooses which tools the five robots have to use.']],
    cases: [
      { t: 'the reader pays off', set: [['#pn-sets', 2]], say: 'Hammers and hooks: the shape reader reaches 33 %, the fixed list 18 %.' },
      { t: 'but not here', set: [['#pn-sets', 1]], say: 'Familiar heads: the reader is even slightly behind the list. That puzzled us, and led to step 03.' },
    ],
  },
  't-ablate': {
    how: [['Draw 64 new dots', 'Starts the next push: the robot gets 64 other dots of the same tool. Click it a few times: the list changes, the shape does not.']],
  },
  'd-ablate/0': {
    how: [['Four switches', 'Each adds one change. We tested them one after the other, so a switch works only where there is a result.']],
    cases: [
      { t: 'the fixed list', set: [['#abl-switches', []]], say: 'The starting point: 18 % with hammers and hooks.' },
      { t: 'fresh dots', set: [['#abl-switches', [0]]], say: 'Nothing left to learn by heart: 32 %.' },
      { t: 'the best recipe', set: [['#abl-switches', [0, 1]]], say: 'With the shape reader: 42 %. This is “shape alone” from now on.' },
      { t: 'too much of a good thing', set: [['#abl-switches', [0, 1, 2]]], say: 'More information about the surface, and 12 points are gone.' },
      { t: 'twice as many dots', set: [['#abl-switches', [0, 1, 2, 3]]], say: '33 instead of 30 %: no clear difference.' },
    ],
  },
  'd-ablate/1': {
    how: [['Push with', 'Chooses the tools. Grey bars may be chance, coloured ones are clear: turquoise helps, orange hurts.']],
    cases: [
      { t: 'new head types', set: [['#abl-set', 1]], say: 'Three clear effects: two good ones and a bad one.' },
      { t: 'familiar heads', set: [['#abl-set', 0]], say: 'The shape reader turns grey: here it makes no clear difference.' },
    ],
  },
  'd-both/0': {
    how: [['Push with', 'Chooses which tools the three robots have to use.']],
    cases: [
      { t: 'familiar heads', set: [['#both-sets', 1]], say: 'Each ability alone: a little over half. Together: 72 %.' },
      { t: 'new head types', set: [['#both-sets', 2]], say: 'The lead holds with hammers and hooks: 56 % against about 40 %.' },
    ],
  },
  'd-both/1': {
    how: [['Tool', 'Chooses one tool. The picture shows it, the bars show how each robot does with it.']],
    cases: [
      { t: 'more than the sum', set: [['#both-tools', 0]], say: 'Alone 26 and 11 %, together 72 %.' },
      { t: 'memory does the work', set: [['#both-tools', 2]], say: 'With this hammer the shape alone is useless. The combination falls back on its memory.' },
      { t: 'still too long', set: [['#both-tools', 3]], say: 'Even together only 19 %: no training tool was this long.' },
    ],
  },
  'check-a': {
    how: [['Column titles', 'Click one to sort the table by it.']],
    cases: [
      { t: 'best with known tools', set: [['#board', 1]], say: 'Many robots are close together at the top.' },
      { t: 'best with new head types', set: [['#board', 3]], say: 'Now the field spreads out, and the fixed list drops from fourth place to second last.' },
    ],
  },
  'd-confirm/0': {
    how: [['Push with', 'Chooses one of three groups of fresh tools.']],
    cases: [
      { t: 'the fair repeat', set: [['#conf-sets', 0]], say: 'New tools with familiar heads again: 58 %, with a clear lead.' },
      { t: 'a head type nobody planned', set: [['#conf-sets', 2]], say: 'Forks: 59 %, as good as with familiar heads.' },
    ],
  },
  'd-confirm/1': {
    how: [['Robot', 'Chooses who is tricked.'], ['Trick', 'Changes one thing while the finished robot pushes. Dark bars are the normal result, bright ones the result with the trick.']],
    cases: [
      { t: 'lie about the shape', set: [['#probe-pol', 0], ['#probe-sw', 1]], say: '72 % become 10 %. It believes what it is told.' },
      { t: 'make it forget', set: [['#probe-pol', 0], ['#probe-sw', 2]], say: '72 % become 15 %. It cannot do without its memory either.' },
      { t: 'a realistic mistake', set: [['#probe-pol', 0], ['#probe-sw', 3]], say: 'A blurry scan hardly matters. That is good news for a real robot.' },
    ],
  },
  'd-confirm/2': {
    how: [['Push with', 'Chooses the tools. The bars split all pushes of shape + memory into success and five kinds of failure.']],
    cases: [
      { t: 'the usual failure', set: [['#fail-sets', 2]], say: 'A quarter of the pushes leave the path by more than 3.5 cm.' },
      { t: 'a different failure', set: [['#fail-sets', 4]], say: 'With these hammers and hooks the disk slips away: 38 %.' },
    ],
  },
  't-scale': {
    how: [['Colour buttons', 'Show or hide one group of tools.']],
    cases: [
      { t: 'the gap', set: [['#cov-toggles', [0, 4]]], say: 'Turquoise: the 16 training tools. White: the test tools. Many white dots lie outside.' },
      { t: 'more of the same', set: [['#cov-toggles', [0, 1, 2, 4]]], say: '256 tools fill the space much better.' },
      { t: 'bigger ones', set: [['#cov-toggles', [0, 3, 4]]], say: 'Orange: the tools we built bigger on purpose. They reach the outer white dots.' },
    ],
  },
  'd-scale/0': {
    how: [['Training tools', 'How many different tools the robot practised with: 16, 64, 256 or 1,024.'], ['Switch', 'The collection of 256 tools of which half are bigger. Oversized means longer, or reaching further sideways, than any of the first 16.']],
    cases: [
      { t: 'where we were', set: [['#bank', 0]], say: '59 % overall, and only 31 % with oversized tools.' },
      { t: 'four times the tools', set: [['#bank', 1]], say: '78 % overall. Oversized tools double to 63 %.' },
      { t: 'sixteen times more', set: [['#bank', 3]], say: '1,024 tools: 79 %. Hardly better than 64.' },
      { t: 'bigger tools', set: [['#stretch', true]], say: 'Not more tools, but bigger ones: 82 %, and 73 % with oversized tools.' },
    ],
  },
  'd-scale/1': {
    how: [['Switch', 'Compares the three robots after training with 16 or with 256 tools, on all 48 new tools.']],
    cases: [
      { t: '16 tools', set: [['#rank-sw', false]], say: 'Only the combination is good.' },
      { t: '256 tools', set: [['#rank-sw', true]], say: 'Shape alone has caught up. Memory alone stays behind.' },
    ],
  },
  't-use': {
    how: [['Buttons', 'Dark parts are hidden from the robot. Switch on “solid object” to see where the head ends.']],
    cases: [
      { t: 'only the head', set: [['#use-regions', 1]], say: 'All the robot sees is the hammer head.' },
      { t: 'only the last 2 cm', set: [['#use-regions', 2]], say: 'A tiny piece, and still nearly enough, as the next slide shows.' },
      { t: 'only the support', set: [['#use-regions', 4]], say: 'The robot does not know what is at the end of the stick.' },
    ],
  },
  'd-use/0': {
    how: [['It remembers the last …', 'Everything older is wiped. The bar above the chart shows how short that is within a 10 s push.'], ['Push with', 'Chooses the tools.']],
    cases: [
      { t: 'no memory', set: [['#win', 0], ['#win-set', 0]], say: 'One moment only: both robots are lost.' },
      { t: 'half a second', set: [['#win', 3], ['#win-set', 0]], say: 'Enough for the robot that knows the shape: it loses 3 points. Memory alone loses 12.' },
      { t: 'the whole push', set: [['#win', 6], ['#win-set', 0]], say: 'The normal case. Beyond one second little is added.' },
    ],
  },
  'd-use/1': {
    how: [['It sees', 'The part of the tool the robot is told about. The 3D picture darkens the rest. The bars show what that costs.'], ['Push with', 'Chooses the tools.']],
    cases: [
      { t: 'only the head', set: [['#reg-btn', 1], ['#reg-set', 0]], say: 'Shape + memory does not even notice.' },
      { t: 'only the last 2 cm', set: [['#reg-btn', 2], ['#reg-set', 0]], say: 'Shape alone loses 14 points, shape + memory only 3.' },
      { t: 'only the support', set: [['#reg-btn', 4], ['#reg-set', 1]], say: 'The worst case: −40 for shape alone, −26 with a memory.' },
    ],
  },
  'd-use/2': {
    how: [['Switch', 'Compares the robot before and after its training.']],
    cases: [
      { t: 'untrained', set: [['#crit-sw', false]], say: 'The tip stands out, probably because it is the outermost part.' },
      { t: 'trained', set: [['#crit-sw', true]], say: 'The support rises to almost 2 ×, the head falls below 1 ×.' },
    ],
  },
  'd-tools/0': {
    how: [['Length', 'From the wrist to the end of the tool.'], ['Sideways reach', 'The widest part, measured from the middle.'], ['Tip off-centre', 'How far the pushing end sits to the side. Never more than the reach, so the two sliders push each other.'], ['Support', 'Only compares with tools built this way.']],
    cases: [
      { t: 'small and straight', set: [['#tool-kind', 1], ['#tl', 6], ['#tv', 3], ['#to', 0.5]], say: 'All three robots are good. Feeling is enough.' },
      { t: 'tip far to the side', set: [['#tool-kind', 0], ['#tl', 15], ['#tv', 13], ['#to', 11]], say: 'Memory alone collapses: it has to find the tip by touch.' },
      { t: 'long but centred', set: [['#tool-kind', 0], ['#tl', 24], ['#tv', 5], ['#to', 1.5]], say: 'Length alone is not the problem: memory alone does much better here than with a tip to the side.' },
      { t: 'nothing like it', set: [['#tool-kind', 0], ['#tl', 2], ['#tv', 19], ['#to', 14.5]], say: 'No such tool was tested. The slide says so instead of guessing.' },
    ],
  },
  'd-tools/1': {
    how: [['Sort by', 'Splits the 200 tools into groups by one feature.']],
    cases: [
      { t: 'the clearest divider', set: [['#range-par', 3]], say: 'Tip position: follow the orange bars from 89 down to 38 %.' },
      { t: 'does length matter?', set: [['#range-par', 1]], say: 'Less than expected for the robots that know the shape: 92 to 78 %.' },
      { t: 'heavy tools', set: [['#range-par', 5]], say: 'The only range of weight where shape + memory is ahead, by 4 points.' },
    ],
  },
  'd-tools/2': {
    how: [['Show', 'Turns each robot on or off.']],
    cases: [
      { t: 'all three', set: [['#head-pol', [0, 1, 2]]], say: 'Sorted by shape alone, from easy (left) to hard (right).' },
      { t: 'memory alone', set: [['#head-pol', [2]]], say: 'Pyramids are easy to feel out (76 %), plates are not (44 %).' },
    ],
  },
  'd-tools/3': {
    how: [['Time since the start', 'When we look into the robot.'], ['Look for the', 'What we try to read out. 1 = it can be told perfectly, 0 = no better than guessing.']],
    cases: [
      { t: 'the very first moment', set: [['#hs', 0], ['#hs-desc', 0]], say: 'Before any push, memory alone already “knows” much of the length: 0.67.' },
      { t: 'after 0.6 s', set: [['#hs', 2], ['#hs-desc', 0]], say: 'The view at that moment says as much as the memory: 0.95 and 0.92.' },
      { t: 'the tip is harder', set: [['#hs', 2], ['#hs-desc', 1]], say: 'Where the tip sits can only be told half as well: about 0.5.' },
    ],
  },
  'check-b': {
    how: [['Switch', 'Shows the three robots after training with 16 or with 256 tools. Turquoise: the best in each row.']],
    cases: [
      { t: '16 tools', set: [['#cb-sw', false]], say: 'Shape + memory wins every row.' },
      { t: '256 tools', set: [['#cb-sw', true]], say: 'Shape alone takes five of the eight rows. Memory alone takes none.' },
    ],
  },
  'd-posture/0': {
    how: [['Everyone starts', 'The height of the common start. Bright bars: each tool’s own start. Faded bars: the same start for all.']],
    cases: [
      { t: 'a familiar height', set: [['#post-ver', 0]], say: 'Memory alone falls to a third of its success, the others lose less.' },
      { t: 'never practised', set: [['#post-ver', 1]], say: 'Now everybody falls. The height itself is the problem.' },
    ],
  },
  'd-posture/1': {
    how: [['Move the start', 'Up looks like a longer tool, back does not.'], ['By', 'How far we move it: 3, 6 or 9 cm.']],
    cases: [
      { t: 'a small step back', set: [['#off-dir', 1], ['#off', 0]], say: '3 cm back: hardly anyone notices.' },
      { t: 'up, the test case', set: [['#off-dir', 0], ['#off', 1]], say: '6 cm up: memory alone loses 22 points, the others about 7.' },
      { t: 'far up', set: [['#off-dir', 0], ['#off', 2]], say: '9 cm up hurts everyone, even the robot that is told the shape.' },
    ],
  },
  'd-posture/2': {
    how: [['Time since the start', 'When we look into the robot that has only its memory.'], ['Look for the', 'What we try to read out. 1 = it can be told perfectly, 0 = no better than guessing.']],
    cases: [
      { t: 'at the start', set: [['#sh', 0], ['#sh-desc', 0]], say: 'Its own start gives the length away. A common start gives nothing away.' },
      { t: 'after one second', set: [['#sh', 2], ['#sh-desc', 0]], say: 'Now it has found the length by pushing: 0.71.' },
      { t: 'the tip stays vague', set: [['#sh', 2], ['#sh-desc', 1]], say: 'Where the tip sits is much harder to feel: 0.29.' },
    ],
  },
  'd-train/0': {
    how: [['Two switches', 'Each adds one change to the practice. All four combinations were trained.']],
    cases: [
      { t: 'before', set: [['#tr-pc', false], ['#tr-tc', false]], say: 'The best robot so far: 82 %.' },
      { t: 'only the coach', set: [['#tr-pc', true], ['#tr-tc', false]], say: '86 %.' },
      { t: 'only the rule', set: [['#tr-pc', false], ['#tr-tc', true]], say: '87 %.' },
      { t: 'both', set: [['#tr-pc', true], ['#tr-tc', true]], say: '89 %. This is the final robot. Only the fresh hammers and hooks do not gain.' },
    ],
  },
  'd-train/1': {
    how: [['What could be chance?', 'Training the same robot again gives a slightly different result. Picking other tools would, too. The second button allows for both and is stricter.']],
    cases: [
      { t: 'the planned test', set: [['#tr-ci', 0]], say: 'All three gains are clearly above zero.' },
      { t: 'the strict test', set: [['#tr-ci', 1]], say: 'Two bars turn grey. Only both changes together remain certain.' },
    ],
  },
  'd-train/2': {
    how: [['Switch', 'Compares how often each kind of failure happens, before and after the two changes.']],
    cases: [
      { t: 'before', set: [['#tr-fail-sw', false]], say: 'The longest bar is the near miss.' },
      { t: 'after', set: [['#tr-fail-sw', true]], say: 'Every bar shrinks, not only the near miss.' },
    ],
  },
  'd-train/3': {
    how: [['The push succeeds', 'Makes the limit one step stricter.'], ['The push fails', 'Makes it one step looser.']],
    cases: [
      { t: 'an easy tool', set: [['#cur-chart', { level: 4 }]], say: 'After four successes it practises at the real rule, 2.5 cm.' },
      { t: 'a hard tool', set: [['#cur-chart', { level: 0 }]], say: 'It keeps failing, so it may stay at 3.5 cm and still learn something.' },
    ],
  },
  'd-objects/0': {
    how: [['Push a', 'Swaps the object. The drawing compares it with the training disk (dashed). The bars show what that costs or brings.']],
    cases: [
      { t: 'the worst one', set: [['#obj-btn', 0]], say: 'One centimetre less radius costs the final robot 26 points.' },
      { t: 'like ice', set: [['#obj-btn', 4]], say: 'The slippery disk: −11 to −13 for everyone.' },
      { t: 'easier than training', set: [['#obj-btn', 3]], say: 'The heavy disk stays where it is put: +2 to +4.' },
      { t: 'a box that turns', set: [['#obj-btn', 7]], say: 'The rectangle rotates when it is not hit in the middle.' },
    ],
  },
  'd-novel/0': {
    how: [['Pictures', 'Click a tool: it appears in 3D and the bars show how the four robots do with it.']],
    cases: [
      { t: 'a racket', set: [['#nov-grid', 44]], say: '96 % with the final robot.' },
      { t: 'strange but easy', set: [['#nov-grid', 24]], say: 'Two arms, unlike anything in training: 99 %.' },
      { t: 'the hoe', set: [['#nov-grid', 43]], say: 'With the squeegee, the hardest everyday tool: 73 %.' },
      { t: 'the weak spot', set: [['#nov-grid', 15]], say: 'This rake: 48 %.' },
    ],
  },
  'd-novel/1': {
    how: [['Robot', 'Chooses whose results are shown.']],
    cases: [
      { t: 'final robot', set: [['#nov-pol', 0]], say: 'Above 80 % in every group.' },
      { t: 'shape alone', set: [['#nov-pol', 2]], say: 'It stumbles over new structures: 67 %.' },
    ],
  },
  'd-novel/3': {
    how: [['Dots', 'Every dot is one tool. Hold the mouse over it to read its name and success.']],
  },
  'd-paths/0': {
    how: [['Path', 'Chooses a kind of path. The drawing shows it with the 2.5 cm band, the bars the final robot’s success, next to the practised kind it differs from.']],
    cases: [
      { t: 'what it practised', set: [['#np-btn', 0]], say: '89 % on the straight path it knows.' },
      { t: 'a little to the side', set: [['#np-btn', 2]], say: '45° to the side: 34 points lost.' },
      { t: 'fully to the side', set: [['#np-btn', 3]], say: '90° to the side: almost never completed.' },
      { t: 'longer is fine', set: [['#np-btn', 4]], say: '6 cm longer: only 5 points lost.' },
    ],
  },
  'd-vdisks/0': {
    how: [['Push a', 'Chooses the object. The bars show the two robots that practised with varied disks next to the final robot and shape alone, which practised with one.']],
    cases: [
      { t: 'the target', set: [['#vd-btn', 1]], say: 'The small disk: about 2 points better with memory, which may be chance.' },
      { t: 'a slippery disk', set: [['#vd-btn', 5]], say: 'Shape alone with varied disks does best; with one disk it does worst.' },
      { t: 'a new shape', set: [['#vd-btn', 8]], say: 'The rectangle, never practised: varied practice with memory is 4.3 points behind.' },
    ],
  },
  'd-vdisks/1': {
    how: [['Compare', 'Switches between the robot with memory and shape alone: each practised with varied disks, minus the same robot practised with one disk.']],
    cases: [
      { t: 'with memory', set: [['#vd-cmp', 0]], say: 'No gain anywhere; the new shapes are harder.' },
      { t: 'without memory', set: [['#vd-cmp', 1]], say: 'About +5 points nearly everywhere.' },
    ],
  },
  'd-vpaths/0': {
    how: [['Path', 'Chooses a kind of path. The bars compare the two robots that practised varied paths with the final robot.']],
    cases: [
      { t: 'the big gap', set: [['#vp-btn', 3]], say: '90° to the side: from 0 to 67 %.' },
      { t: 'the usual path', set: [['#vp-btn', 0]], say: 'The price: 4.5 points on the straight path.' },
      { t: 'never practised', set: [['#vp-btn', 7]], say: 'The S-curve: no gain.' },
    ],
  },
  'd-vpaths/1': {
    how: [['Compare', 'Switches between the gain of varied paths and the cost of adding varied disks.']],
    cases: [
      { t: 'the gain', set: [['#vp-cmp', 0]], say: '+22 points on the five practised kinds.' },
      { t: 'the cost', set: [['#vp-cmp', 1]], say: 'About −20 points everywhere.' },
    ],
  },
};
