/* -*- mode: c++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*- */

/*
  Copyright (C) 2018 Klaus Spanderen

 This file is part of QuantLib, a free-software/open-source library
 for financial quantitative analysts and developers - http://quantlib.org/

 QuantLib is free software: you can redistribute it and/or modify it
 under the terms of the QuantLib license.  You should have received a
 copy of the license along with this program; if not, please email
 <quantlib-dev@lists.sf.net>. The license is also available online at
 <https://www.quantlib.org/license.shtml>.

 This program is distributed in the hope that it will be useful, but WITHOUT
 ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
 FOR A PARTICULAR PURPOSE.  See the license for more details.
*/

#include "toplevelfixture.hpp"
#include "utilities.hpp"
#include <ql/math/randomnumbers/rngtraits.hpp>
#include <ql/math/integrals/gausslobattointegral.hpp>
#include <ql/math/statistics/generalstatistics.hpp>
#include <ql/pricingengines/blackformula.hpp>
#include <ql/pricingengines/vanilla/analyticcevengine.hpp>
#include <ql/pricingengines/vanilla/fdcevvanillaengine.hpp>
#include <ql/methods/finitedifferences/utilities/cevrndcalculator.hpp>
#include <ql/shared_ptr.hpp>

using namespace QuantLib;
using boost::unit_test_framework::test_suite;

BOOST_FIXTURE_TEST_SUITE(QuantLibTests, TopLevelFixture)

BOOST_AUTO_TEST_SUITE(FdCevTests)

class ExpectationFct {
  public:
    ExpectationFct(const CEVRNDCalculator& calculator, Time t)
    : t_(t), calculator_(calculator) { }

    Real operator()(Real f) const { return f*calculator_.pdf(f, t_); }

  private:
    const Time t_;
    const CEVRNDCalculator& calculator_;
};


BOOST_AUTO_TEST_CASE(testLocalMartingale) {
    BOOST_TEST_MESSAGE(
        "Testing local martingale property of CEV process with PDF...");

    const Time t = 1.0;

    const Real f0 = 2.1;
    const Real alpha = 1.75;
    const Real betas[] = {-2.4, 0.23, 0.9, 1.1, 1.5};

    for (Real beta : betas) {
        const CEVRNDCalculator rndCalculator(f0, alpha, beta);

        const Real eps = 1e-10;
        const Real tol = 100*eps;

        const Real upperBound = 10*rndCalculator.invcdf(1-eps, t);

        const Real expectationValue = GaussLobattoIntegral(10000, eps)(
            ExpectationFct(rndCalculator, t), QL_EPSILON, upperBound);

        const Real diff = expectationValue-f0;


        if (beta < 1.0 && std::fabs(diff) > tol) {
            BOOST_ERROR("CEV process should be a martingale for beta < 1.0"
                        << "\n    expected:   " << f0
                        << std::scientific
                        << "\n    difference  " << diff
                        << "\n    tolerance:  " << tol);
        }

        if (beta > 1.0 && diff > -tol) {
            BOOST_ERROR("CEV process should only be a local martingale "
                        "for beta > 1.0. Expectation is E[F_t|F_0] < F_0"
                        << "\n    E[F_t|F_0]: " << expectationValue
                        << "\n    F_0:        " << f0);
        }

        // check local martingale property with Monte-Carlo simulation
        const Size nSims = 5000;

        const Size nSteps = 2000;
        const Real dt = t / nSteps;
        const Real sqrtDt = std::sqrt(dt);

        GeneralStatistics stat;
        const PseudoRandom::rng_type mt(MersenneTwisterUniformRng(42));

        if (beta > 1.2) {
            for (Size i=0; i < nSims; ++i) {
                Real f = f0;
                for (Size j=0; j < nSteps; ++j) {
                    f += alpha * std::pow(f, beta) * mt.next().value * sqrtDt;
                    f = std::max(0.0, f);

                    if (f == 0.0) break; // absorbing boundary
                }
                stat.add(f - f0);
            }

            const Real calculated = stat.mean();
            const Real error = stat.errorEstimate();

            if (std::fabs(calculated - diff) > 2.35*error) {
                BOOST_ERROR(
                    "failed to calculate local martingale property "
                    "by Monte-Carlo Simulation for beta > 1.0. "
                            << "\n    E[F_t|F_0]   : " << expectationValue
                            << "\n    E_MC[F_t|F_0]: " << calculated + f0
                            << "\n    error_MC     : " << error
                            << "\n    difference   : " << std::fabs(calculated - diff)
                            << "\n    tolerance    : " << 2.35*error);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(testFdmCevOp) {
    BOOST_TEST_MESSAGE(
            "Testing FDM constant elasticity of variance (CEV) operator...");

    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Date maturityDate = today + Period(12, Months);
    const Real strike = 2.3;

    const Option::Type optionTypes[] = { Option::Call, Option::Put};

    const ext::shared_ptr<Exercise> exercise =
        ext::make_shared<EuropeanExercise>(maturityDate);

    for (auto optionType : optionTypes) {
        const ext::shared_ptr<PlainVanillaPayoff> payoff =
            ext::make_shared<PlainVanillaPayoff>(optionType, strike);

        const ext::shared_ptr<YieldTermStructure> rTS =
            flatRate(today, 0.15, dc);

        const Real f0 = 2.1;
        const Real alpha = 0.75;

        const Real betas[] = { -2.0, -0.5, 0.45, 0.6, 0.9, 1.45 };
        for (Real beta : betas) {

            VanillaOption option(payoff, exercise);
            option.setPricingEngine(ext::make_shared<AnalyticCEVEngine>(
                f0, alpha, beta, Handle<YieldTermStructure>(rTS)));

            const Real analyticNPV = option.NPV();

            const Real eps = 1e-3;

            option.setPricingEngine(ext::make_shared<AnalyticCEVEngine>(
                f0*(1+eps), alpha, beta, Handle<YieldTermStructure>(rTS)));
            const Real analyticUpNPV = option.NPV();

            option.setPricingEngine(ext::make_shared<AnalyticCEVEngine>(
                f0*(1-eps), alpha, beta, Handle<YieldTermStructure>(rTS)));
            const Real analyticDownNPV = option.NPV();

            const Real analyticDelta = (analyticUpNPV - analyticDownNPV)
                /(2*eps*f0);

            option.setPricingEngine(ext::make_shared<FdCEVVanillaEngine>(
                f0, alpha, beta, Handle<YieldTermStructure>(rTS),
                100, 1000, 1, 1.0, 1e-6));

            const Real calculatedNPV = option.NPV();
            const Real calculatedDelta = option.delta();

            const Real tol = 0.01;
            if (std::fabs(calculatedNPV - analyticNPV) > tol
                || std::fabs(calculatedDelta - analyticDelta) > tol) {
                BOOST_ERROR(
                    "failed to calculate vanilla option prices/delta "
                    << "\n    beta            : " << beta
                    << "\n    option type     : "
                    << ((payoff->optionType() == Option::Call) ? "Call" : "Put")
                    << "\n    analytic npv    : " << analyticNPV
                    << "\n    pde npv         : " << calculatedNPV
                    << "\n    npv difference  : "
                    << std::fabs(calculatedNPV - analyticNPV)
                    << "\n    tolerance       : " << tol
                    << "\n    analytic delta  : " << analyticDelta
                    << "\n    pde delta       : " << calculatedDelta
                    << "\n    delta difference: "
                    << std::fabs(calculatedDelta - analyticDelta)
                    << "\n    tolerance       : " << tol);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(testAnalyticCevEngineBetaOne) {
    BOOST_TEST_MESSAGE(
            "Testing analytic CEV engine at beta=1 (the Black limit)...");

    // at beta=1 the process is geometric Brownian motion, so the price must
    // equal the Black formula with stdDev = alpha*sqrt(t); the closed form's
    // degrees of freedom diverge there.

    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Date maturityDate = today + Period(12, Months);
    const Real strike = 2.3;
    const Real f0 = 2.1;
    const Real alpha = 0.75;

    const ext::shared_ptr<Exercise> exercise =
        ext::make_shared<EuropeanExercise>(maturityDate);
    const ext::shared_ptr<YieldTermStructure> rTS = flatRate(today, 0.15, dc);
    const Time t = dc.yearFraction(today, maturityDate);
    const DiscountFactor discount = rTS->discount(maturityDate);

    for (Real beta : std::vector<Real>{1.0, 1.0 - 1e-6, 1.0 + 1e-6}) {
        for (Option::Type optionType : {Option::Call, Option::Put}) {
            const ext::shared_ptr<PlainVanillaPayoff> payoff =
                ext::make_shared<PlainVanillaPayoff>(optionType, strike);
            VanillaOption option(payoff, exercise);
            option.setPricingEngine(ext::make_shared<AnalyticCEVEngine>(
                f0, alpha, beta, Handle<YieldTermStructure>(rTS)));

            Real calculatedNPV = option.NPV();
            Real expectedNPV = discount *
                blackFormula(optionType, strike, f0, alpha*std::sqrt(t));

            if (!std::isfinite(calculatedNPV)) {
                BOOST_ERROR("AnalyticCEVEngine produced a non-finite price "
                            "at beta=" << beta);
            } else if (std::fabs(calculatedNPV - expectedNPV) > 1e-6) {
                BOOST_ERROR("AnalyticCEVEngine at beta=" << beta
                            << " should match the Black price: expected "
                            << expectedNPV << ", got " << calculatedNPV);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(testAnalyticCevEngineBetaOneLargeForward) {
    BOOST_TEST_MESSAGE("Testing analytic CEV engine near beta=1 for a large forward...");

    // Inside the Black band the local volatility of dF = alpha*F^beta*dW is
    // alpha*f^(beta-1), which differs from alpha by a relative 4e-4 for
    // f = 100 and beta = 1 - 9e-5. It is evaluated at the geometric mean of
    // the forward and the strike, which follows the skew of the closed form
    // to first order in beta-1.

    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Date maturityDate = today + Period(10, Years);
    const Real strike = 160.0;
    const Real f0 = 100.0;
    const Real alpha = 0.3;
    const Real beta = 1.0 - 9.0e-5;

    const ext::shared_ptr<Exercise> exercise = ext::make_shared<EuropeanExercise>(maturityDate);
    const ext::shared_ptr<YieldTermStructure> rTS = flatRate(today, 0.05, dc);
    const Time t = dc.yearFraction(today, maturityDate);
    const DiscountFactor discount = rTS->discount(maturityDate);

    for (Option::Type optionType : {Option::Call, Option::Put}) {
        const ext::shared_ptr<PlainVanillaPayoff> payoff =
            ext::make_shared<PlainVanillaPayoff>(optionType, strike);
        VanillaOption option(payoff, exercise);
        option.setPricingEngine(
            ext::make_shared<AnalyticCEVEngine>(f0, alpha, beta, Handle<YieldTermStructure>(rTS)));

        const Real stdDev = alpha * std::pow(std::sqrt(f0 * strike), beta - 1.0) * std::sqrt(t);
        const Real expectedNPV = discount * blackFormula(optionType, strike, f0, stdDev);
        QL_CHECK_SMALL(option.NPV() - expectedNPV, 1e-9);
    }
}

BOOST_AUTO_TEST_CASE(testAnalyticCevEngineBlackBandContinuity) {
    BOOST_TEST_MESSAGE("Testing analytic CEV engine across the edge of the Black band...");

    // The Black limit and the closed form describe the same model, so the
    // price must not jump where the engine switches from one to the other.
    // The price keeps moving with beta, so the jump is measured against a
    // linear extrapolation of the closed-form prices from outside the band.
    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Date maturityDate = today + Period(10, Years);
    const ext::shared_ptr<Exercise> exercise =
        ext::make_shared<EuropeanExercise>(maturityDate);
    const Real f0 = 100.0, vol = 0.2;
    const Real inside = 1.0-0.99e-4, outside = 1.0-1.01e-4, farther = 1.0-1.51e-4;
    const Real step = (inside-outside)/(outside-farther);

    struct Case { Real strike, rate; };
    for (const Case& c : std::vector<Case>{{160.0, -0.02}, {100.0, 0.05}}) {
        const Handle<YieldTermStructure> rTS(flatRate(today, c.rate, dc));
        for (Option::Type type : {Option::Call, Option::Put}) {
            VanillaOption option(
                ext::make_shared<PlainVanillaPayoff>(type, c.strike), exercise);
            std::vector<Real> prices;
            for (Real beta : std::vector<Real>{inside, outside, farther}) {
                option.setPricingEngine(ext::make_shared<AnalyticCEVEngine>(
                    f0, vol*std::pow(f0, 1.0-beta), beta, rTS));
                prices.push_back(option.NPV());
            }
            QL_CHECK_SMALL(prices[0] - prices[1] - step*(prices[1]-prices[2]), 1e-6);
        }
    }
}

BOOST_AUTO_TEST_SUITE_END()

BOOST_AUTO_TEST_SUITE_END()
