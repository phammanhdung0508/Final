import json

from backend.agent.loop import ToolBatch
from backend.agent.tools import ToolCall
from backend.store_api import demo as store_demo


class BrowserDemoModel:
    def complete(self, request):
        context = json.loads(request.question)
        results = context['tool_results']
        if 'open a product' in context['staff_question'].casefold():
            if not results:
                return ToolBatch((ToolCall('products1', 'find_products', {'query': 'guitar', 'limit': 1}),))
            latest = results[-1]
            if latest['tool'] == 'find_products':
                product_id = latest['result']['items'][0]['product_id']
                return ToolBatch((ToolCall('summary1', 'get_product_summary', {'product_id': product_id}),))
            summary = latest['result']
            return ToolBatch((ToolCall('finish1', 'finish_voc_answer', {
                'answer': 'This product has a review-period summary.', 'answer_kind': 'answer',
                'citations': [summary['evidence_id']],
                'navigation': {'page': 'product', 'product_id': summary['product_id']},
            }),))
        if 'set the dashboard to 2022' in context['staff_question'].casefold():
            if not results:
                return ToolBatch((ToolCall('compare1', 'compare_periods', {
                    'first_from': '2022-01-01', 'first_to': '2022-12-01',
                    'second_from': '2021-01-01', 'second_to': '2021-12-01',
                }),))
            comparison = results[-1]['result']
            return ToolBatch((ToolCall('finish1', 'finish_voc_answer', {
                'answer': 'I set the dashboard date range to 2022-01-01 through 2022-12-01. The comparison evidence is shown below.',
                'answer_kind': 'answer', 'citations': [comparison['evidence_id']],
                'date_filter': {'date_from': '2022-01-01', 'date_to': '2022-12-01'},
            }),))
        if not results:
            return ToolBatch((ToolCall('summary1', 'get_dashboard_summary', {}),))
        summary = results[-1]['result']
        metrics = summary['metrics']
        scope = summary['scope']['current']
        count = metrics['volume']['value']
        sample = metrics['volume']['sample_size']
        answer = (f"There are {count} reviews from {scope['period']['date_from']} to "
                  f"{scope['period']['date_to']} (sample size {sample}).")
        return ToolBatch((ToolCall('finish1', 'finish_voc_answer', {
            'answer': answer, 'answer_kind': 'answer', 'citations': [summary['evidence_id']],
        }),))


def demo():
    return store_demo(voc_model=BrowserDemoModel())
