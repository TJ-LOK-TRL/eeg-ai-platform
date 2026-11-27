import { Route, Routes } from 'react-router-dom';

import { BuilderPage } from './modules/builder/BuilderPage';
import { BenchmarkPage } from './modules/benchmark/BenchmarkPage';
import { DatasetsPage } from './modules/datasets/DatasetsPage';
import { HomePage } from './pages/HomePage';
import { LoginPage } from './pages/LoginPage';
import { RequireAuth } from './shared/auth/RequireAuth';
import { Layout } from './shared/layout/Layout';

function App(): JSX.Element {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route
        element={
          <RequireAuth>
            <Layout />
          </RequireAuth>
        }
      >
        <Route path="/" element={<HomePage />} />
        <Route path="/builder" element={<BuilderPage />} />
        <Route path="/benchmarks" element={<BenchmarkPage />} />
        <Route path="/datasets" element={<DatasetsPage />} />
      </Route>
    </Routes>
  );
}

export default App;
