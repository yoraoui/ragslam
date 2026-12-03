"""Ask the running RAGS-SLAM node a question.

    ros2 run ragslam ask "where did you see the power strip?"
    ros2 run ragslam ask --go "take me to the kitchen sink"     (also sends a Nav2 goal if the
                                                                 node was started with navigate:=true)
    ros2 run ragslam ask -i                                      (interactive)
"""
import argparse
import json
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class Asker(Node):
    def __init__(self):
        super().__init__('ragslam_ask')
        self.pub = self.create_publisher(String, '/ragslam/question', 10)
        self.answers = []
        self.create_subscription(String, '/ragslam/answer', lambda m: self.answers.append(m.data), 10)

    def ask(self, q, timeout=180.0):
        t0 = time.time()
        while self.pub.get_subscription_count() == 0 and time.time() - t0 < 5:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self.pub.get_subscription_count() == 0:
            return None
        self.answers.clear()
        self.pub.publish(String(data=q))
        while time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.2)
            for a in self.answers:
                d = json.loads(a)
                if d.get('question') == q:
                    return d
        return {'answer': '(timeout)'}


def show(d, verbose):
    if d is None:
        print('RAGS-SLAM node not running (no subscriber on /ragslam/question).')
        return
    print(f"\n>>> {d.get('answer')}")
    if d.get('goal'):
        print(f"    goal (ragslam_map): x={d['goal'][0]:.2f}  y={d['goal'][1]:.2f}")
    if d.get('time'):
        print(f"    time: {d['time']}")
    for e in d.get('evidence', [])[:3]:
        print(f"    - ep {e['id']} @({e['position'][0]:.1f},{e['position'][1]:.1f}) "
              f"{e['last_seen']} [{e['status']}]: {e['caption']}")
    if verbose:
        print('    tools:', json.dumps(d.get('trace', [])))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('question', nargs='*')
    ap.add_argument('-i', '--interactive', action='store_true')
    ap.add_argument('-v', '--verbose', action='store_true')
    args, _ = ap.parse_known_args(argv if argv is not None else sys.argv[1:])
    rclpy.init()
    n = Asker()
    try:
        if args.question:
            show(n.ask(' '.join(args.question)), args.verbose)
        if args.interactive or not args.question:
            while True:
                try:
                    q = input('\nask> ').strip()
                except EOFError:
                    break
                if q in ('', 'q', 'quit', 'exit'):
                    break
                show(n.ask(q), args.verbose)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
