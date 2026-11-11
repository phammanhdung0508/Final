const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require(process.env.PLAYWRIGHT_PACKAGE || 'playwright');

const origin = process.env.MLFLOW_UI_ORIGIN || 'http://127.0.0.1:5000';
assert.ok(['127.0.0.1', 'localhost', '[::1]'].includes(new URL(origin).hostname));
assert.equal(new URL(origin).protocol, 'http:');
const runName = `browser-${new Date().toISOString().replace(/[:.]/g, '-')}`;
const output = path.resolve(process.env.MLFLOW_UI_OUTPUT || path.join('data/reports/mlflow-dashboard-implementation', runName));
assert.ok(!fs.existsSync(output), `Refusing to overwrite existing browser evidence: ${output}`);
const report = { origin, outboundRequests: [], pageErrors: [], passed: false };
fs.mkdirSync(output, { recursive: true });

async function verify() {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE,
    headless: true,
  });
  try {
    const context = await browser.newContext({ viewport: { width: 1920, height: 1080 } });
    await context.route('**/*', (route) => {
      if (new URL(route.request().url()).origin === origin) return route.continue();
      report.outboundRequests.push(route.request().url());
      return route.abort();
    });
    const page = await context.newPage();
    page.on('pageerror', (error) => report.pageErrors.push(error.message));
    await page.goto(`${origin}/#/experiments`);
    await page.getByText('Musical_Instruments', { exact: true }).first().click();
    await page.getByRole('button', { name: 'Model training', exact: true }).click();
    await page.getByText('64 matching runs', { exact: true }).waitFor();
    report.runsUrl = page.url();
    await page.getByRole('button', { name: 'Close', exact: true }).click();
    await page.getByRole('button', { name: 'Columns', exact: true }).click();
    for (const [name, enabled] of [
      ['Dataset', false], ['Source', false], ['Models', false], ['Version', false],
      ['model', true], ['condition', true], ['seed', true], ['learning_rate', true],
      ['selected_epoch', true], ['validation_ndcg_at_10', true],
    ]) {
      await page.getByPlaceholder('Search columns').fill(name);
      const checkbox = page.locator('span.du-bois-light-tree-title')
        .filter({ hasText: new RegExp(`^${name}$`) }).last().locator('../..')
        .locator('span.du-bois-light-tree-checkbox');
      const checked = (await checkbox.getAttribute('class')).includes('checkbox-checked');
      if (checked !== enabled) await checkbox.click();
    }
    await page.keyboard.press('Escape');
    for (const handle of await page.locator('.ag-header-cell-resize').all()) {
      if (await handle.isVisible()) await handle.dblclick();
    }
    report.columns = [...new Set((await page.getByRole('columnheader').allTextContents())
      .map((text) => text.trim()).filter(Boolean))];
    await page.screenshot({ path: path.join(output, 'runs-table.png') });
    report.selectedRuns = [];
    for (const identity of ['training-mi-v1/run-1', 'research-training-v1/run-1']) {
      const href = await page.getByText(identity, { exact: true }).first()
        .evaluate((element) => element.closest('a').getAttribute('href'));
      const runId = href.match(/[0-9a-f]{32}/)?.[0];
      assert.ok(runId, `Missing run ID in ${href}`);
      report.selectedRuns.push({ identity, runId });
      const row = page.getByText(identity, { exact: true }).first()
        .locator('xpath=ancestor::*[@role="row"]').first();
      await row.getByRole('checkbox', { name: /row selection/ }).check();
    }
    await page.getByRole('button', { name: 'Compare', exact: true }).click();
    await page.getByText('epoch_validation_ndcg_at_10', { exact: true }).first().waitFor();
    report.compareUrl = page.url();
    await page.getByText('epoch_validation_ndcg_at_10', { exact: true }).first().click();
    await page.getByText('Step', { exact: true }).first().waitFor();
    report.curveUrl = page.url();
    report.curves = [];
    for (const metric of ['epoch_validation_ndcg_at_10', 'epoch_loss']) {
      if (metric === 'epoch_loss') {
        await page.goto(report.compareUrl);
        await page.getByText(metric, { exact: true }).first().click();
      }
      for (const batch of ['training-mi-v1', 'research-training-v1']) {
        await page.getByText(`${batch}/run-1 (${metric})`, { exact: true }).waitFor();
      }
      const downloadPromise = page.waitForEvent('download');
      await page.getByRole('button', { name: /Download data/ }).click();
      const download = await downloadPromise;
      const csvPath = path.join(output, `${metric}.csv`);
      await download.saveAs(csvPath);
      const csv = fs.readFileSync(csvPath, 'utf8');
      const lines = csv.trim().split(/\r?\n/);
      assert.equal(lines.shift(), 'run_id,key,value,step,timestamp');
      const rows = lines.map((line) => line.split(','));
      let pointCount = 0;
      for (const { identity, runId } of report.selectedRuns) {
        const [batch, sourceId] = identity.split('/');
        const sourceRoot = process.env.MLFLOW_SOURCE_ROOT || path.resolve('data/reports');
        const source = JSON.parse(fs.readFileSync(path.join(sourceRoot, batch, 'runs', sourceId, 'result.json')));
        assert.equal(source.spec.condition, 'all_ratings');
        report.selectedCondition = 'all_ratings';
        const expected = source.epochs.map((epoch) => [
          epoch.epoch,
          metric === 'epoch_loss' ? epoch.mean_total_loss :
            batch === 'training-mi-v1' ? epoch.score : epoch.overall_metrics['NDCG@10'],
          epoch.epoch,
        ]);
        const actual = rows.filter((row) => row[0] === runId).map((row) => {
          assert.equal(row.length, 5);
          assert.equal(row[1], metric);
          return [Number(row[3]), Number(row[2]), Number(row[4])];
        }).sort((a, b) => a[0] - b[0]);
        assert.deepEqual(actual, expected, `Exported ${metric} differs from ${identity}`);
        pointCount += actual.length;
      }
      assert.equal(rows.length, pointCount);
      report.curves.push({ metric, pointsVerified: pointCount, csv: path.basename(csvPath) });
      await page.screenshot({ path: path.join(output, `${metric}.png`) });
    }
    await page.goto(report.runsUrl);
    await page.getByText('64 matching runs', { exact: true }).waitFor();
    await page.getByRole('button', { name: 'More options', exact: true }).click();
    const tableDownloadPromise = page.waitForEvent('download');
    await page.getByRole('menuitem', { name: 'Download 64 runs', exact: true }).click();
    const tableDownload = await tableDownloadPromise;
    const tableCsvPath = path.join(output, 'runs-table.csv');
    await tableDownload.saveAs(tableCsvPath);
    const tableCsv = fs.readFileSync(tableCsvPath, 'utf8');
    assert.equal(tableCsv.trim().split(/\r?\n/).length, 65);
    for (const { identity } of report.selectedRuns) assert.ok(tableCsv.includes(identity));
    report.tableCsvRows = 64;
    const search = page.getByPlaceholder(/metrics.rmse/);
    await search.fill("tags.condition = 'all_ratings'");
    await search.press('Enter');
    await page.getByText('32 matching runs', { exact: true }).waitFor();
    report.filteredRuns = 32;
    await page.getByText('training-mi-v1/run-1', { exact: true }).first().click();
    await page.getByText('Description', { exact: true }).first().waitFor();
    await page.getByRole('button', { name: 'Edit description', exact: true }).waitFor();
    report.descriptionControlVisible = true;
    assert.equal(report.outboundRequests.length, 0);
    assert.equal(report.pageErrors.length, 0);
    report.passed = true;
    console.log(JSON.stringify(report, null, 2));
  } finally {
    await browser.close();
    fs.writeFileSync(path.join(output, 'browser-verification.json'), JSON.stringify(report, null, 2) + '\n');
  }
}

verify().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
