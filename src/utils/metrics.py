"""Validated aggregate metrics; incomplete rows fail instead of silently changing denominators."""
import math
from ..domain import integer


def compute_metrics(results):
    if not results:
        return dict(success_rate=0., avg_reward=0., avg_steps=0., avg_collisions=0., task_completion_rate=0.)
    required = {'reward','steps','success','collisions','tasks_completed','total_tasks'}
    for result in results:
        if not required <= result.keys():
            raise ValueError('Episode metrics missing required fields: ' + str(required-result.keys()))
        integer(result['total_tasks'],'total_tasks',1); integer(result['tasks_completed'],'tasks_completed')
        integer(result['steps'],'steps'); integer(result['collisions'],'collisions')
        if (not isinstance(result['success'],bool) or isinstance(result['reward'],bool)
                or not isinstance(result['reward'],(int,float))):
            raise ValueError('Invalid metric types')
        if (not 0 <= result['tasks_completed'] <= result['total_tasks'] or result['collisions'] > result['steps']
                or not math.isfinite(result['reward'])):
            raise ValueError('Invalid episode metrics')
        if bool(result['success']) != (result['tasks_completed'] == result['total_tasks']):
            raise ValueError('Success disagrees with delivery count')
    n = len(results)
    return {'success_rate':sum(r['success'] for r in results)/n,
            'avg_reward':sum(r['reward'] for r in results)/n,
            'avg_steps':sum(r['steps'] for r in results)/n,
            'avg_collisions':sum(r['collisions'] for r in results)/n,
            'task_completion_rate':sum(r['tasks_completed']/r['total_tasks'] for r in results)/n}
