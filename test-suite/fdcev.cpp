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
#include <ql/math/distributions/normaldistribution.hpp>
#include <ql/math/integrals/gausslobattointegral.hpp>
#include <ql/math/randomnumbers/rngtraits.hpp>
#include <ql/math/statistics/generalstatistics.hpp>
#include <ql/methods/finitedifferences/utilities/cevrndcalculator.hpp>
#include <ql/pricingengines/blackformula.hpp>
#include <ql/pricingengines/vanilla/analyticcevengine.hpp>
#include <ql/pricingengines/vanilla/fdcevvanillaengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/shared_ptr.hpp>
#include <ql/termstructures/yield/discountcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <boost/math/special_functions/gamma.hpp>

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
        const auto payoff =
            ext::make_shared<PlainVanillaPayoff>(optionType, strike);

        const auto rTS =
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

BOOST_AUTO_TEST_CASE(testAnalyticCevPutCallParity) {
    BOOST_TEST_MESSAGE(
        "Testing put-call parity of the analytic CEV engine...");

    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Date maturityDate = today + Period(12, Months);
    const ext::shared_ptr<Exercise> exercise =
        ext::make_shared<EuropeanExercise>(maturityDate);

    const Real f0 = 100.0, alpha = 0.30;
    const Real betas[] = {-0.5, 0.0, 0.45, 0.9, 0.99, 1.1, 1.5};
    const Real strikes[] = {80.0, 100.0, 120.0};
    const Real rates[] = {0.03, 0.15};

    for (Real rate : rates) {
        const ext::shared_ptr<YieldTermStructure> rTS =
            flatRate(today, rate, dc);

        for (Real beta : betas) {
            for (Real strike : strikes) {
                VanillaOption call(
                    ext::make_shared<PlainVanillaPayoff>(Option::Call, strike),
                    exercise);
                VanillaOption put(
                    ext::make_shared<PlainVanillaPayoff>(Option::Put, strike),
                    exercise);

                call.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
                    f0, alpha, beta, Handle<YieldTermStructure>(rTS)));
                put.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
                    f0, alpha, beta, Handle<YieldTermStructure>(rTS)));

                // call - put = disc*(E[f_T] - strike), where the
                // discounted expectation E[f_T*disc] equals f0 for
                // beta <= 1 (true martingale starting from f0) and
                // f0*gamma_p(delta/2-1, x0/(2*tau)) for beta > 1 (strict
                // local martingale, bounded by f0 but not by f0*disc),
                // evaluated at the effective time tau of the drifted
                // process.
                const DiscountFactor discount = rTS->discount(maturityDate);
                Real expectedForward = f0 - strike*discount;
                if (beta > 1.0) {
                    const Time tau = detail::cevEffectiveTime(alpha, beta, *rTS, 0.0,
                        rTS->timeFromReference(maturityDate));
                    const Real delta = (1.0-2.0*beta)/(1.0-beta);
                    const Real x0 = std::pow(f0, 2.0*(1.0-beta))
                        /((1.0-beta)*(1.0-beta));

                    expectedForward = f0*boost::math::gamma_p(
                        Real(0.5*delta-1.0), Real(x0/(2.0*tau))) - strike*discount;
                }

                const Real residual =
                    call.NPV() - put.NPV() - expectedForward;
                const Real tol = 1e-8*(f0+strike);

                if (std::fabs(residual) > tol) {
                    BOOST_ERROR(
                        "put-call parity violated"
                        << "\n    rate            : " << rate
                        << "\n    beta            : " << beta
                        << "\n    strike          : " << strike
                        << "\n    call npv        : " << call.NPV()
                        << "\n    put npv         : " << put.NPV()
                        << "\n    residual        : " << residual
                        << "\n    tolerance       : " << tol);
                }
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(testAnalyticCevBlackLimit) {
    BOOST_TEST_MESSAGE(
        "Testing the Black limit of the drifted analytic CEV engine at beta=1...");

    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Date maturityDate = today + Period(12, Months);
    const ext::shared_ptr<Exercise> exercise =
        ext::make_shared<EuropeanExercise>(maturityDate);

    const Real f0 = 100.0, alpha = 0.30;
    const ext::shared_ptr<YieldTermStructure> rTS =
        flatRate(today, 0.03, dc);
    const DiscountFactor discount = rTS->discount(maturityDate);
    const Time maturity = rTS->timeFromReference(maturityDate);

    const Option::Type optionTypes[] = { Option::Call, Option::Put };
    const Real strikes[] = {80.0, 100.0, 120.0};

    for (auto optionType : optionTypes) {
        for (Real strike : strikes) {
            const ext::shared_ptr<PlainVanillaPayoff> payoff =
                ext::make_shared<PlainVanillaPayoff>(optionType, strike);
            for (Real beta : std::vector<Real>{
                     1.0-5e-5, 1.0-1e-6, 1.0, 1.0+1e-6, 1.0+5e-5}) {
                // Black price at the lognormal volatility of the
                // unit-volatility process run for the effective time, with
                // the local volatility taken at the geometric mean of the
                // spot and the discounted strike
                const Real black = blackFormula(
                    payoff, f0/discount,
                    std::pow(std::sqrt(f0*strike*discount), beta-1.0)
                        *std::sqrt(detail::cevEffectiveTime(alpha, beta, *rTS, 0.0, maturity)),
                    discount);
                VanillaOption option(payoff, exercise);
                option.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
                    f0, alpha, beta, Handle<YieldTermStructure>(rTS)));

                const Real calculated = option.NPV();

                // inside the band the engine returns the Black price
                const Real tol = 1e-10*black;

                if (std::fabs(calculated - black) > tol) {
                    BOOST_ERROR(
                        "failed to reproduce the Black limit"
                        << "\n    beta            : " << beta
                        << "\n    option type     : "
                        << ((optionType == Option::Call) ? "Call" : "Put")
                        << "\n    strike          : " << strike
                        << "\n    black price     : " << black
                        << "\n    calculated      : " << calculated
                        << "\n    difference      : "
                        << std::fabs(calculated - black)
                        << "\n    tolerance       : " << tol);
                }

            }
        }
    }
}

BOOST_AUTO_TEST_CASE(testAnalyticCevKnownValues) {
    BOOST_TEST_MESSAGE(
        "Testing analytic CEV engine values against closed forms and "
        "Monte Carlo anchors...");

    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Date maturityDate = today + Period(12, Months);
    const ext::shared_ptr<Exercise> exercise =
        ext::make_shared<EuropeanExercise>(maturityDate);

    const Real f0 = 100.0, alpha = 0.30;
    const Real rate = 0.03;
    const ext::shared_ptr<YieldTermStructure> rTS = flatRate(today, rate, dc);
    const DiscountFactor discount = rTS->discount(maturityDate);
    const Time maturity = rTS->timeFromReference(maturityDate);

    // 1. Cox and Ross (1976) closed form for the absolute diffusion
    //    dS = rS dt + alpha dW, i.e. beta = 0
    //    (the absorption at zero is negligible here: f0 is about 330 standard
    //    deviations away from it)
    {
        // a strike near the forward keeps d moderate, so the volatility
        // dependent term of the closed form stays material at the tolerance
        const Real strike = 103.0;
        const Real forward = f0/discount;
        const Real sqrtV = alpha*std::sqrt(
            (std::exp(2*rate*maturity)-1.0)/(2*rate));
        const Real d = (forward - strike)/sqrtV;
        const Real expected = discount*((forward - strike)
            * CumulativeNormalDistribution()(d)
            + sqrtV*NormalDistribution()(d));

        VanillaOption option(
            ext::make_shared<PlainVanillaPayoff>(Option::Call, strike),
            exercise);
        option.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
            f0, alpha, 0.0, Handle<YieldTermStructure>(rTS)));

        const Real calculated = option.NPV();
        if (std::fabs(calculated - expected) > 1e-5) {
            BOOST_ERROR(
                "failed to reproduce the Cox-Ross closed form at beta=0"
                << "\n    expected        : " << expected
                << "\n    calculated      : " << calculated
                << "\n    difference      : "
                << std::fabs(calculated - expected));
        }
    }

    // 2. Monte Carlo anchors. Euler discretization with antithetic paths
    //    and an exact GBM control variate, 2x200000 paths, seed 20261125;
    //    the standard error of each value is below 0.0005.
    {
        const Real mcValues[][2] = {
            { 0.999, 13.2300 },
            { 0.99,  12.7611 },
            { 0.95,  10.8955 },
            { 0.9,    8.9994 },
            { 0.5,    3.2017 },
            { 1.1,   20.0291 }
        };

        for (const auto& mcValue : mcValues) {
            const Real beta = mcValue[0];

            VanillaOption option(
                ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0),
                exercise);
            option.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
                f0, alpha, beta, Handle<YieldTermStructure>(rTS)));

            const Real calculated = option.NPV();
            if (std::fabs(calculated - mcValue[1]) > 0.005) {
                BOOST_ERROR(
                    "failed to reproduce the Monte Carlo anchor value"
                    << "\n    beta            : " << beta
                    << "\n    expected        : " << mcValue[1]
                    << "\n    calculated      : " << calculated
                    << "\n    difference      : "
                    << std::fabs(calculated - mcValue[1])
                    << "\n    tolerance       : 0.005");
            }
        }
    }

    // 3. zero rate invariance: at zero rates the drifted transform
    //    reduces to the plain Schroder noncentral chi-squared formula
    {
        const ext::shared_ptr<YieldTermStructure> rTS0 =
            flatRate(today, 0.0, dc);
        // beta < 1 values: Schroder's formula evaluated with scipy.stats.ncx2
        const Real r0Values[][3] = {
            { 0.999,  90.0, 16.9649458981 },
            { 0.999, 110.0,  8.08624096975 },
            { 0.95,   90.0, 14.8930447001 },
            { 0.95,  100.0,  9.48434259877 },
            { 0.95,  110.0,  5.71842357822 },
            { 0.9,   100.0,  7.54031962747 },
            { 0.8,   100.0,  4.76193587653 },
            { 0.5,   100.0,  1.19679317903 },
            { 0.2,   100.0,  0.300629054252 },
            { 0.0,   100.0,  0.11968268412 },
            { -0.5,  100.0,  0.0119682684681 },
            { 1.1,   100.0, 18.7928971285 },
            { 1.5,   100.0,  1.85310127805 }
        };

        for (const auto& r0Value : r0Values) {
            const Real beta = r0Value[0];
            const Real strike = r0Value[1];

            VanillaOption option(
                ext::make_shared<PlainVanillaPayoff>(Option::Call, strike),
                exercise);
            option.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
                f0, alpha, beta, Handle<YieldTermStructure>(rTS0)));

            const Real calculated = option.NPV();
            if (std::fabs(calculated - r0Value[2]) > 1e-9) {
                BOOST_ERROR(
                    "zero-rate value differs from the driftless "
                    "Schroder value"
                    << "\n    beta            : " << beta
                    << "\n    strike          : " << strike
                    << "\n    expected        : " << r0Value[2]
                    << "\n    calculated      : " << calculated
                    << "\n    difference      : "
                    << std::fabs(calculated - r0Value[2]));
            }
        }

        // a direct beta > 1 put value, independently verified by pdf
        // quadrature: for beta > 1 the process is a strict local martingale
        // with E[f_T] = f0*gamma_p(delta/2-1, x0/(2t)) < f0, so the put
        // is large even at the money
        {
            VanillaOption option(
                ext::make_shared<PlainVanillaPayoff>(Option::Put, 100.0),
                exercise);
            option.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
                f0, alpha, 1.5, Handle<YieldTermStructure>(rTS0)));

            const Real calculated = option.NPV();
            if (std::fabs(calculated - 81.9268415697) > 1e-6) {
                BOOST_ERROR(
                    "beta > 1 put value differs from the independently "
                    "verified value"
                    << "\n    expected        : " << 81.9268415697
                    << "\n    calculated      : " << calculated
                    << "\n    difference      : "
                    << std::fabs(calculated - 81.9268415697)
                    << "\n    tolerance       : 1e-6");
            }
        }
    }

    // 4. the engine's quadrature of the effective time under a non-zero
    //    flat rate is checked against the closed form of the integral
    {
        const Real strike = 100.0;

        for (Real beta : std::vector<Real>{0.5, 1.1}) {
            const Time effectiveTime = alpha*alpha
                *(1.0 - std::exp(-2.0*(1.0-beta)*rate*maturity))
                /(2.0*(1.0-beta)*rate);

            const CEVCalculator unitVolCalculator(f0, 1.0, beta);
            const Real expected = unitVolCalculator.value(
                Option::Call, strike*discount, effectiveTime);

            VanillaOption option(
                ext::make_shared<PlainVanillaPayoff>(Option::Call, strike),
                exercise);
            option.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
                f0, alpha, beta, Handle<YieldTermStructure>(rTS)));

            const Real calculated = option.NPV();
            if (std::fabs(calculated - expected) > 1e-9) {
                BOOST_ERROR(
                    "failed to integrate the effective time over a flat rate"
                    << "\n    beta            : " << beta
                    << "\n    expected        : " << expected
                    << "\n    calculated      : " << calculated
                    << "\n    difference      : "
                    << std::fabs(calculated - expected)
                    << "\n    tolerance       : 1e-9");
            }
        }

        // at beta = 1 the effective time is the bare squared volatility
        // times the interval
        if (std::fabs(detail::cevEffectiveTime(alpha, 1.0, *rTS, 0.0, maturity)
                      - alpha*alpha*maturity) > 1e-12) {
            BOOST_ERROR(
                "the beta = 1 effective time is not alpha^2*(end-start)");
        }
    }
}

BOOST_AUTO_TEST_CASE(testAnalyticCevExpiredOption) {
    BOOST_TEST_MESSAGE("Testing the drifted analytic CEV engine on an expired "
        "option...");

    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;
    Settings::instance().includeReferenceDateEvents() = true;

    const Handle<YieldTermStructure> rTS(flatRate(today, 0.03, dc));

    // the exercise date at the curve's reference date gives a zero
    // maturity: the engine rejects it
    VanillaOption option(
        ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0),
        ext::make_shared<EuropeanExercise>(today));
    option.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
        100.0, 0.30, 0.9, rTS));

    BOOST_CHECK_THROW(option.NPV(), QuantLib::Error);

    // inside the Black band the same input is rejected, not priced
    option.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
        100.0, 0.30, 1.0, rTS));

    BOOST_CHECK_THROW(option.NPV(), QuantLib::Error);
}

BOOST_AUTO_TEST_CASE(testCevEffectiveTimeWithNonzeroStart) {
    BOOST_TEST_MESSAGE("Testing the CEV effective time on sub-intervals...");

    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Real alpha = 0.30, beta = 0.7, rate = 0.04;
    const Time start = 0.4, end = 1.3;

    // flat curve: closed form depending on the interval length only
    const ext::shared_ptr<YieldTermStructure> flat = flatRate(today, rate, dc);
    const Real k = 2.0*(1.0-beta);
    const Real flatExpected = alpha*alpha *
        (1.0 - std::exp(-k*rate*(end-start))) / (k*rate);
    const Real flatCalculated = detail::cevEffectiveTime(alpha, beta, *flat, start, end);
    if (std::fabs(flatCalculated - flatExpected) > 1e-12*flatExpected) {
        BOOST_ERROR("failed to reproduce the flat curve effective time"
                    << "\n    expected   : " << flatExpected
                    << "\n    calculated : " << flatCalculated);
    }

    // beta = 1: geometric Brownian motion, alpha^2 times the interval length
    const Real gbm = detail::cevEffectiveTime(alpha, 1.0, *flat, start, end);
    QL_CHECK_CLOSE(gbm, alpha*alpha*(end-start), 1e-10);

    BOOST_CHECK_THROW(detail::cevEffectiveTime(alpha, beta, *flat, end, end), Error);
    BOOST_CHECK_THROW(detail::cevEffectiveTime(alpha, beta, *flat, end, start), Error);

    // curve with a forward rate jump: compare with a fine midpoint sum.
    // The jump is a kink of the integrand, which limits the 64 point rule
    // on one panel to about 1e-6 relative accuracy here.
    const ext::shared_ptr<YieldTermStructure> kinked =
        ext::make_shared<DiscountCurve>(
            std::vector<Date>{today, today + Period(6, Months),
                              today + Period(24, Months)},
            std::vector<DiscountFactor>{
                1.0, std::exp(-0.01*0.5),
                std::exp(-0.01*0.5 - 0.12*1.5)}, dc);
    const Size n = 200000;
    const Real h = (end-start)/n;
    Real sum = 0.0;
    const DiscountFactor dStart = kinked->discount(start);
    for (Size i = 0; i < n; ++i)
        sum += std::pow(kinked->discount(start + (i+0.5)*h)/dStart, k);
    const Real kinkedExpected = alpha*alpha*h*sum;
    const Real kinkedCalculated =
        detail::cevEffectiveTime(alpha, beta, *kinked, start, end);
    if (std::fabs(kinkedCalculated - kinkedExpected) > 1e-5*kinkedExpected) {
        BOOST_ERROR("failed to reproduce the kinked curve effective time"
                    << "\n    expected   : " << kinkedExpected
                    << "\n    calculated : " << kinkedCalculated);
    }

    // long maturity with an early forward rate jump: the integral of
    // exp(-k*int r) has a closed form for a piecewise flat forward curve.
    // The kink at 3 years is resolved only if the rule is applied per year.
    const Real r1 = 0.01, r2 = 0.15, kink = 3.0, horizon = 30.0;
    const ext::shared_ptr<YieldTermStructure> longKinked =
        ext::make_shared<DiscountCurve>(
            std::vector<Date>{today, today + 365*3, today + 365*30},
            std::vector<DiscountFactor>{
                1.0, std::exp(-r1*kink),
                std::exp(-r1*kink - r2*(horizon-kink))}, dc);
    const Real longExpected =  // alpha = 1, beta = 0: k = 2
        (1.0 - std::exp(-2.0*r1*kink))/(2.0*r1)
        + std::exp(-2.0*r1*kink)
            *(1.0 - std::exp(-2.0*r2*(horizon-kink)))/(2.0*r2);
    QL_CHECK_CLOSE(detail::cevEffectiveTime(1.0, 0.0, *longKinked, 0.0, horizon),
                   longExpected, 1e-3);
}

BOOST_AUTO_TEST_CASE(testDriftedCevReactsToRateCurve) {
    BOOST_TEST_MESSAGE("Testing that the drifted CEV engine follows the rate curve...");

    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const auto quote = ext::make_shared<SimpleQuote>(0.01);
    const Handle<YieldTermStructure> rTS(
        ext::make_shared<FlatForward>(today, Handle<Quote>(quote), dc));

    VanillaOption option(
        ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0),
        ext::make_shared<EuropeanExercise>(today + Period(12, Months)));

    option.setPricingEngine(
        ext::make_shared<AnalyticDriftedCEVEngine>(100.0, 0.30, 0.8, rTS));

    const Real before = option.NPV();
    quote->setValue(0.06);
    const Real after = option.NPV();

    // a higher rate raises the call price of the drifted asset by
    // several units here; a stale cached value would not move
    if (after - before < 1.0) {
        BOOST_ERROR("the price did not follow the rate curve"
                    << "\n    at 1% : " << before
                    << "\n    at 6% : " << after);
    }
}

BOOST_AUTO_TEST_CASE(testDriftedCevRejectsNonVanillaPayoffs) {
    BOOST_TEST_MESSAGE("Testing that the drifted CEV engine rejects non-vanilla payoffs...");

    // the closed-form values are vanilla prices, so a
    // digital payoff would be priced silently wrong
    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Handle<YieldTermStructure> rTS(flatRate(today, 0.03, dc));
    VanillaOption digital(
        ext::make_shared<CashOrNothingPayoff>(Option::Call, 100.0, 1.0),
        ext::make_shared<EuropeanExercise>(today + Period(12, Months)));

    digital.setPricingEngine(
        ext::make_shared<AnalyticDriftedCEVEngine>(100.0, 0.3, 0.5, rTS));
    BOOST_CHECK_THROW(digital.NPV(), Error);
}

BOOST_AUTO_TEST_CASE(testDriftedAnalyticEngineRejectsAmericanExercise) {
    BOOST_TEST_MESSAGE(
        "Testing that the drifted analytic CEV engine rejects early exercise...");

    const Date today = Date(22, February, 2018);
    Settings::instance().evaluationDate() = today;

    const Handle<YieldTermStructure> rTS(flatRate(today, 0.03, Actual365Fixed()));
    VanillaOption option(
        ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0),
        ext::make_shared<AmericanExercise>(today, today + Period(12, Months)));
    option.setPricingEngine(
        ext::make_shared<AnalyticDriftedCEVEngine>(100.0, 0.3, 0.5, rTS));
    BOOST_CHECK_THROW(option.NPV(), Error);
}

BOOST_AUTO_TEST_CASE(testDriftedCevAtZeroRate) {
    BOOST_TEST_MESSAGE(
        "Testing the drifted CEV engine against the forward engine at zero rates...");

    // the forward engine prices a driftless forward and discounts it; the
    // drifted engine prices an asset with drift given by the curve. The two
    // conventions coincide at zero rates and differ at positive rates.
    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    // local volatility 0.30 at f0 = 100 for beta = 0.8
    const Real f0 = 100.0, alpha = 0.30*std::pow(100.0, 0.2);
    const ext::shared_ptr<Exercise> exercise =
        ext::make_shared<EuropeanExercise>(today + Period(12, Months));
    const ext::shared_ptr<PlainVanillaPayoff> payoff =
        ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0);
    VanillaOption option(payoff, exercise);

    const Handle<YieldTermStructure> zero(flatRate(today, 0.0, dc));
    option.setPricingEngine(ext::make_shared<AnalyticCEVEngine>(
        f0, alpha, 0.8, zero));
    const Real forwardNpv = option.NPV();
    option.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
        f0, alpha, 0.8, zero));
    QL_CHECK_SMALL(option.NPV() - forwardNpv, 1e-9);

    const Handle<YieldTermStructure> positive(flatRate(today, 0.03, dc));
    option.setPricingEngine(ext::make_shared<AnalyticCEVEngine>(
        f0, alpha, 0.8, positive));
    const Real forward = option.NPV();
    option.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
        f0, alpha, 0.8, positive));
    BOOST_CHECK_GT(option.NPV() - forward, 1.0);
}

BOOST_AUTO_TEST_CASE(testDriftedCevOnKinkedCurve) {
    BOOST_TEST_MESSAGE("Testing the drifted analytic CEV engine on a curve with a kink...");

    // reference value from an independent evaluation of the closed form
    // with the effective time integrated piecewise over the two forward
    // rate segments
    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const std::vector<Date> dates = {today, today + Period(6, Months), today + Period(24, Months)};
    const std::vector<DiscountFactor> discounts = {1.0, std::exp(-0.005), std::exp(-0.185)};
    const Handle<YieldTermStructure> rTS(
        ext::make_shared<DiscountCurve>(dates, discounts, dc));

    VanillaOption option(
        ext::make_shared<PlainVanillaPayoff>(Option::Call, 90.0),
        ext::make_shared<EuropeanExercise>(today + 547));
    option.setPricingEngine(
        ext::make_shared<AnalyticDriftedCEVEngine>(100.0, 3.0, 0.5, rTS));

    QL_CHECK_SMALL(option.NPV() - 26.204519, 1e-4);
}

BOOST_AUTO_TEST_CASE(testDriftedCevMatchesForwardEngineWithEffectiveVolatility) {
    BOOST_TEST_MESSAGE(
        "Testing the drifted analytic CEV engine against the forward engine "
        "with the time-averaged volatility...");

    // With deterministic rates the forward f/disc(0,T) follows a driftless
    // CEV process with volatility alpha*(disc(0,T)/disc(0,s))^(beta-1), so
    // AnalyticCEVEngine started at f0/disc(0,T) with the volatility
    // alphaEff = sqrt(t_eff/T)*disc(0,T)^(beta-1) prices the same option.
    // The effective-time quadrature itself is pinned by its own test.
    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const std::vector<Date> dates = {today, today + Period(6, Months), today + Period(24, Months)};
    const std::vector<DiscountFactor> discounts = {1.0, std::exp(-0.005), std::exp(-0.185)};
    const std::vector<Handle<YieldTermStructure> > curves = {
        Handle<YieldTermStructure>(flatRate(today, 0.05, dc)),
        Handle<YieldTermStructure>(ext::make_shared<DiscountCurve>(dates, discounts, dc))};

    const Date maturityDate = today + 547;
    const ext::shared_ptr<Exercise> exercise = ext::make_shared<EuropeanExercise>(maturityDate);
    const Real f0 = 100.0;

    for (const Handle<YieldTermStructure>& curve : curves) {
        const Time maturity = curve->timeFromReference(maturityDate);
        const DiscountFactor discount = curve->discount(maturityDate);
        for (Real beta : std::vector<Real>{0.3, 0.7, 1.3, 1.8}) {
            const Real alpha = 0.3*std::pow(f0, 1.0 - beta);
            const Time effectiveTime =
                detail::cevEffectiveTime(alpha, beta, *curve.currentLink(), 0.0, maturity);
            const Real alphaEff = std::sqrt(effectiveTime/maturity)*std::pow(discount, beta - 1.0);
            for (Real strike : std::vector<Real>{70.0, 100.0, 140.0}) {
                for (Option::Type type : {Option::Call, Option::Put}) {
                    VanillaOption option(
                        ext::make_shared<PlainVanillaPayoff>(type, strike), exercise);
                    option.setPricingEngine(
                        ext::make_shared<AnalyticDriftedCEVEngine>(f0, alpha, beta, curve));
                    const Real drifted = option.NPV();
                    option.setPricingEngine(ext::make_shared<AnalyticCEVEngine>(
                        f0/discount, alphaEff, beta, curve));
                    const Real forward = option.NPV();
                    if (std::fabs(drifted - forward) > 1e-8*std::max<Real>(1.0, drifted)) {
                        BOOST_ERROR("drifted and forward engines differ"
                                    << "\n beta:    " << beta
                                    << "\n strike:  " << strike
                                    << "\n type:    " << type
                                    << "\n drifted: " << drifted
                                    << "\n forward: " << forward);
                    }
                }
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(testCevBlackBandWidth) {
    BOOST_TEST_MESSAGE("Testing the width of the CEV Black band...");

    // The width of the band cannot be pinned by price: the Black limit at
    // the geometric-mean volatility and the closed form agree to about
    // 3e-9 on both sides of the edge, by design. The constant is therefore
    // pinned directly, and the prices just inside and outside the band are
    // checked against the Black price at the geometric-mean volatility.
    QL_CHECK_SMALL(detail::cevBlackLimitBandWidth - 1.0e-4, 1.0e-18);

    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Real f0 = 100.0, alpha = 0.30, strike = 130.0;
    const Handle<YieldTermStructure> rTS(flatRate(today, 0.03, dc));
    const Date maturityDate = today + Period(12, Months);
    const auto payoff = ext::make_shared<PlainVanillaPayoff>(Option::Call, strike);
    VanillaOption option(payoff, ext::make_shared<EuropeanExercise>(maturityDate));

    const DiscountFactor discount = rTS->discount(maturityDate);
    const Time maturity = rTS->timeFromReference(maturityDate);

    for (Real beta : std::vector<Real>{1.0-0.9e-4, 1.0-1.1e-4}) {
        const Real black = blackFormula(
            payoff, f0/discount,
            std::pow(std::sqrt(f0*strike*discount), beta-1.0)
                *std::sqrt(detail::cevEffectiveTime(
                    alpha, beta, *rTS.currentLink(), 0.0, maturity)),
            discount);
        option.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
            f0, alpha, beta, rTS));
        const Real npv = option.NPV();
        BOOST_CHECK(std::isfinite(npv));
        QL_CHECK_SMALL(npv - black, 1e-6);
    }
}

BOOST_AUTO_TEST_CASE(testCevPriceContinuousAcrossBlackBand) {
    BOOST_TEST_MESSAGE("Testing the CEV prices across the edge of the Black band...");

    // The Black limit and the closed form describe the same model, so the
    // price must not jump where the engine switches from one to the other.
    // A limit taken at the local volatility of the spot alone drops the
    // first-order skew and jumps by about 6e-4 for a ten-year option struck
    // at 160 with a negative rate. The test does not pin the width of the
    // band, see testCevBlackBandWidth. The price keeps moving with beta (by
    // about 5e-6 per 2e-6 here), so the jump is measured against a linear
    // extrapolation of the closed-form prices from outside the band.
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
                option.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
                    f0, vol*std::pow(f0, 1.0-beta), beta, rTS));
                prices.push_back(option.NPV());
            }
            QL_CHECK_SMALL(prices[0] - prices[1] - step*(prices[1]-prices[2]), 1e-6);
        }
    }
}

BOOST_AUTO_TEST_CASE(testDriftedCevJustOutsideBlackBandShortMaturity) {
    BOOST_TEST_MESSAGE("Testing the drifted analytic CEV engine just outside the Black band...");

    // For a one-day option the noncentral chi-squared evaluation of the
    // closed form can raise just outside the band; the engine must return
    // the Black limit there.
    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Real f0 = 100.0, vol = 0.2;
    const Handle<YieldTermStructure> rTS(flatRate(today, 0.05, dc));
    const ext::shared_ptr<Exercise> exercise =
        ext::make_shared<EuropeanExercise>(today + 1);
    const Time t = rTS->timeFromReference(today + 1);
    const DiscountFactor discount = rTS->discount(today + 1);

    for (Real beta : std::vector<Real>{0.9998, 1.00011}) {
        const Real alpha = vol*std::pow(f0, 1.0-beta);
        for (Real strike : std::vector<Real>{80.0, 90.0, 100.0, 110.0, 120.0}) {
            for (Option::Type type : {Option::Call, Option::Put}) {
                VanillaOption option(
                    ext::make_shared<PlainVanillaPayoff>(type, strike), exercise);
                option.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
                    f0, alpha, beta, rTS));
                Real npv = Null<Real>();
                BOOST_CHECK_NO_THROW(npv = option.NPV());
                const Real black = blackFormula(
                    type, strike, f0/discount, vol*std::sqrt(t), discount);
                QL_CHECK_SMALL(npv - black, 1e-3);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(testDriftedCevClosedFormFailureAwayFromBlackLimit) {
    BOOST_TEST_MESSAGE(
        "Testing a closed-form failure far from beta = 1 is not replaced by the Black limit...");

    // With a tiny volatility and a short maturity the noncentrality of the
    // chi-squared distribution overflows its countable range and boost
    // raises. Close to beta = 1 the engine returns the Black limit; at
    // beta = 0.5 the Black limit is not a valid substitute, so the
    // exception has to propagate.
    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Real f0 = 100.0, alpha = 1e-8;
    const Handle<YieldTermStructure> rTS(flatRate(today, 0.03, dc));
    VanillaOption option(
        ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0),
        ext::make_shared<EuropeanExercise>(today + 1));

    option.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
        f0, alpha, 0.5, rTS));
    BOOST_CHECK_THROW(option.NPV(), std::exception);

    option.setPricingEngine(ext::make_shared<AnalyticDriftedCEVEngine>(
        f0, alpha, 0.9998, rTS));
    BOOST_CHECK(std::isfinite(option.NPV()));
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

            BOOST_CHECK_MESSAGE(std::isfinite(calculatedNPV),
                                "AnalyticCEVEngine produced a non-finite price at beta=" << beta);
            QL_CHECK_SMALL(calculatedNPV - expectedNPV, 1e-6);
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

BOOST_AUTO_TEST_CASE(testAnalyticCevEngineBlackFallback) {
    BOOST_TEST_MESSAGE("Testing the analytic CEV engine fallback to the Black limit...");

    // Just outside the narrow band the noncentral chi-squared evaluation can
    // fail for short maturities; within 1e-2 of beta = 1 the engine then prices
    // with the Black limit at the local volatility alpha*f^(beta-1) taken at the
    // geometric mean of the forward and the strike.
    const Date today = Date(22, February, 2018);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Real f0 = 100.0, vol = 0.2;
    const Handle<YieldTermStructure> rTS(flatRate(today, 0.05, dc));

    // a one-day option throws in the closed form at all of these
    const Date expiry = today + 1;
    const Time t = dc.yearFraction(today, expiry);
    const DiscountFactor discount = rTS->discount(expiry);
    for (Real beta : std::vector<Real>{0.999, 0.9998, 1.00011, 1.001}) {
        const Real alpha = vol * std::pow(f0, 1.0 - beta);
        for (Real strike : std::vector<Real>{80.0, 100.0, 120.0}) {
            for (Option::Type type : {Option::Call, Option::Put}) {
                VanillaOption option(ext::make_shared<PlainVanillaPayoff>(type, strike),
                                     ext::make_shared<EuropeanExercise>(expiry));
                option.setPricingEngine(
                    ext::make_shared<AnalyticCEVEngine>(f0, alpha, beta, rTS));
                const Real npv = option.NPV();
                const Real localVol =
                    alpha * std::pow(std::sqrt(f0 * strike), beta - 1.0);
                const Real expected =
                    discount * blackFormula(type, strike, f0, localVol * std::sqrt(t));
                QL_CHECK_SMALL(npv - expected, 1e-10);
                // and it is the lognormal price at the volatility vol up to the skew
                const Real lognormal =
                    discount * blackFormula(type, strike, f0, vol * std::sqrt(t));
                QL_CHECK_SMALL(npv - lognormal, 1e-3);
            }
        }
    }

    // a one-year option: the closed form works just outside the narrow band, and
    // the Black limit agrees with it to first order in beta - 1
    const Date longExpiry = today + 1 * Years;
    const Time longT = dc.yearFraction(today, longExpiry);
    const DiscountFactor longDiscount = rTS->discount(longExpiry);
    const Real beta = 1.00011;
    const Real alpha = vol * std::pow(f0, 1.0 - beta);
    for (Option::Type type : {Option::Call, Option::Put}) {
        VanillaOption option(ext::make_shared<PlainVanillaPayoff>(type, 120.0),
                             ext::make_shared<EuropeanExercise>(longExpiry));
        option.setPricingEngine(ext::make_shared<AnalyticCEVEngine>(f0, alpha, beta, rTS));
        const Real localVol = alpha * std::pow(std::sqrt(f0 * 120.0), beta - 1.0);
        const Real limit =
            longDiscount * blackFormula(type, 120.0, f0, localVol * std::sqrt(longT));
        QL_CHECK_SMALL(option.NPV() - limit, 1e-4);
    }

    // beyond the fallback band a failure of the closed form is not masked
    VanillaOption far(ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0),
                      ext::make_shared<EuropeanExercise>(expiry));
    far.setPricingEngine(ext::make_shared<AnalyticCEVEngine>(
        f0, vol * std::pow(f0, 1.0 - 1.02), 1.02, rTS));
    BOOST_CHECK_THROW(far.NPV(), std::exception);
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
