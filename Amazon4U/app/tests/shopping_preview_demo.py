import json

from backend.agent.loop import FinalAnswer, ToolBatch
from backend.agent.tools import ToolCall
from backend.store_api import demo as store_demo


class BrowserTestModel:
    def complete(self, request):
        rounds = request.tool_batches
        if request.question == 'Compare the first two':
            if not rounds:
                return ToolBatch((ToolCall('page', 'get_page', {}),))
            if len(rounds) == 1:
                items = json.loads(rounds[0].results[0].content)['items']
                return ToolBatch((ToolCall('compare', 'open_compare', {'product_ids': [row['id'] for row in items[:2]]}),))
            return FinalAnswer('Here are the first two listings in page order.')
        if request.question == 'Put two of these in my basket':
            if not rounds:
                return ToolBatch((ToolCall('page', 'get_page', {}),))
            if len(rounds) == 1:
                [item] = json.loads(rounds[0].results[0].content)['items']
                return ToolBatch((ToolCall('add', 'add_to_cart', {'id': item['id'], 'amount': 2}),))
            return FinalAnswer('Please confirm the proposed change below.')
        if request.question == 'Show me the first one':
            if not rounds:
                group = next(group for group in reversed(request.evidence) if group.tool == 'get_page')
                return ToolBatch((ToolCall('details', 'get_product_details', {'id': group.items[0].product_id}),))
            if len(rounds) == 1:
                details = json.loads(rounds[0].results[0].content)
                excerpt = next(item for item in details['features'] + details['description'] if item['source_id'])
                return ToolBatch((ToolCall('card', 'show_products', {'picks': [{
                    'id': details['id'], 'source_id': excerpt['source_id'], 'reason': 'The archive describes this listing.',
                }]}),))
            return FinalAnswer('Here is the first listing we looked at.')
        return FinalAnswer('This test model has no scripted answer for that question.')


def demo():
    return store_demo(shopping_model=BrowserTestModel())
