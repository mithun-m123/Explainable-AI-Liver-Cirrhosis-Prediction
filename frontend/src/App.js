
import React, { useState, useEffect } from 'react';
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import './App.css';

import Navbar from './components/Navbar';
import Sidebar from './components/Sidebar';
import HomePage from './pages/HomePage';
import DiagnosisPage from './pages/DiagnosisPage';
import ResultsPage from './pages/ResultsPage';
import HistoryPage from './pages/HistoryPage';
import ReportsPage from './pages/ReportsPage';
import DashboardPage from './pages/DashboardPage';
import ChatbotPage from './pages/ChatbotPage';
import PatientsPage from './pages/PatientsPage';

function App() {
  const [sidebarOpen, setSidebarOpen] = useState(true);

  // Restore authentication when the application loads or refreshes.
  const [authState, setAuthState] = useState(() => {
    try {
      const token = localStorage.getItem('auth_token');
      const savedUser = localStorage.getItem('userData');

      if (!token || !savedUser) {
        return {
          authenticated: false,
          user: null,
          role: 'patient'
        };
      }

      const user = JSON.parse(savedUser);

      return {
        authenticated: true,
        user,
        role: user.role || 'patient'
      };
    } catch {
      localStorage.removeItem('auth_token');
      localStorage.removeItem('userData');

      return {
        authenticated: false,
        user: null,
        role: 'patient'
      };
    }
  });

  const userAuthenticated = authState.authenticated;
  const userRole = authState.role;
  const userData = authState.user;

  const [lastPrediction, setLastPrediction] = useState(null);

  const toggleSidebar = () => {
    setSidebarOpen(prev => !prev);
  };

  const handleLogin = (user) => {
    localStorage.setItem('userData', JSON.stringify(user));

    setAuthState({
      authenticated: true,
      user,
      role: user.role || 'patient'
    });
  };

  const handleLogout = () => {
    localStorage.removeItem('userData');
    localStorage.removeItem('auth_token');

    setAuthState({
      authenticated: false,
      user: null,
      role: 'patient'
    });
  };

  useEffect(() => {
    const handleAuthExpired = () => handleLogout();

    window.addEventListener(
      'liverai:auth-expired',
      handleAuthExpired
    );

    return () => {
      window.removeEventListener(
        'liverai:auth-expired',
        handleAuthExpired
      );
    };
  }, []);

  const sidebarClass =
    sidebarOpen && userAuthenticated
      ? 'sidebar-open'
      : 'sidebar-closed';

  return (
    <Router>
      <div className="App">

        <Navbar
          toggleSidebar={toggleSidebar}
          isAuthenticated={userAuthenticated}
          userRole={userRole}
          userData={userData}
          onLogout={handleLogout}
        />

        <div className="app-container">

          {userAuthenticated && (
            <Sidebar
              isOpen={sidebarOpen}
              userRole={userRole}
            />
          )}

          <main className={`main-content ${sidebarClass}`}>

            <Routes>

              {/* Home / Login */}
              <Route
                path="/"
                element={
                  userAuthenticated
                    ? <Navigate to="/diagnosis" replace />
                    : <HomePage onLogin={handleLogin} />
                }
              />

              <Route
                path="/chatbot"
                element={<ChatbotPage />}
              />

              {/* Patient Routes */}
              <Route
                path="/diagnosis"
                element={
                  userAuthenticated
                    ? <DiagnosisPage onPrediction={setLastPrediction} />
                    : <Navigate to="/" replace />
                }
              />

              <Route
                path="/results"
                element={
                  userAuthenticated
                    ? <HistoryPage />
                    : <Navigate to="/" replace />
                }
              />

              <Route
                path="/results/:id"
                element={
                  userAuthenticated
                    ? <ResultsPage prediction={lastPrediction} />
                    : <Navigate to="/" replace />
                }
              />

              <Route
                path="/reports"
                element={
                  userAuthenticated
                    ? <ReportsPage />
                    : <Navigate to="/" replace />
                }
              />

              {/* Doctor / Admin Routes */}
              <Route
                path="/dashboard"
                element={
                  userAuthenticated &&
                  ['doctor', 'admin'].includes(userRole)
                    ? <DashboardPage />
                    : <Navigate to="/diagnosis" replace />
                }
              />

              <Route
                path="/patients"
                element={
                  userAuthenticated &&
                  ['doctor', 'admin'].includes(userRole)
                    ? <PatientsPage />
                    : <Navigate to="/diagnosis" replace />
                }
              />

              {/* Fallback */}
              <Route
                path="*"
                element={
                  <Navigate
                    to={userAuthenticated ? '/diagnosis' : '/'}
                    replace
                  />
                }
              />

            </Routes>

          </main>
        </div>
      </div>
    </Router>
  );
}

export default App;
