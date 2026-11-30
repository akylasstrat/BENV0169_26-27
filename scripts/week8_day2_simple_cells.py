"""Supplied, explicit MPC examples for the paired Tutorial 8.2 notebooks."""
import textwrap
import nbformat as nbf


def example_cells(kind):
    cells = []

    def md(key, source):
        cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(source).strip(), id='w82-'+key))

    def code(key, source):
        cells.append(nbf.v4.new_code_cell(textwrap.dedent(source).strip(), id='w82-'+key,
                                        metadata={'tags': ['supplied']}))

    if kind == 'forecast':
        md('simple-forecast-text', r'''
        ### Worked example: follow MPC under forecast noise and bias

        Trace this supplied loop for C1 and C2. The CVXPY formulation is the
        one above: minimise the bill plus the lower-comfort penalty, with a hard
        upper bound. Each solve produces 48 actions; apply only `P.value[0]`.
        The helper `forecast_table` supplies the prescribed synthetic forecasts
        for each origin. It belongs to the experiment setup; future realised
        weather enters the forecast through that specified error injection.

        For future leads j=1,...,47, the supplied forecast is

        $$\widehat T_{o,k+j|k}=T_{o,k+j}
          +\underbrace{\color{red}{\beta_f+\eta_{k,j}}}_{\text{forecast perturbation}}.$$

        C1 uses zero bias and independent $\eta_{k,j}\sim\mathcal N(0,1^2)$ °C.
        C2 uses $\beta_f=1.5$ °C and zero noise. Both retain the exact current
        outdoor nowcast at j=0.

        Both cases use exact sensors and the controlled one-state reference:

        $$T^{\mathrm{true}}_{k+1}=(1-b)T^{\mathrm{true}}_k+bT_{o,k}
          +hP_k^{\mathrm{act}},\qquad
          T^{\mathrm{meas}}_{k+1}=T^{\mathrm{true}}_{k+1},\qquad h=c\,\mathrm{COP}.$$

        [The simulator advances from boundary k to k+1 using the applied action
        and actual outdoor temperature. Its returned temperature initialises the
        next solve.] This reference isolates forecast error. Tutorial 8.1's
        [two-state reference](tutorial_8_1_model_predictive_control.ipynb#reference-plant)
        also includes fabric dynamics, gains and noise.

        ```text
        Build the CVXPY problem and store the initial measurement.
        for each interval k:
            1. Read the stored measurement.
            2. Gather the current nowcast, issued forecasts and schedules.
            3. Set each Parameter individually and solve.
            4. Select the first planned action.
            5. Advance the reference and store the next measurement.
            6. Repeat with the same 48-interval horizon.
        ```

        The loop assumes complete inputs and successful solves for these supplied
        cases. The batch runner retains acceptance checks and backup handling for
        the wider experiments. Follow the forecast updates and measurement
        feedback here, then use the comparisons below to interpret the outcomes.
        ''')
        code('simple-forecast', r'''
        import cvxpy as cp

        def simple_forecast_mpc(operation,model,case,day,seed=11,N=48,M=48,gamma=25.):
            dt=model['sampling_interval_hours']
            b=model['loss_coefficient_per_step']
            h=model['heat_coefficient_c_per_kw_step']*model['nominal_cop']
            pmax=model['heat_pump_max_electric_kw']
            forecast=forecast_table(operation,day,case,innovations(seed,M,N),M,N,dt)
            times=pd.date_range(day,periods=M,freq=pd.Timedelta(hours=dt))
            schedule=operation[['import_price_gbp_per_kwh','comfort_min_c','comfort_max_c']]
            solver,options=solver_configuration()

            P=cp.Variable(N)
            T=cp.Variable(N+1)
            slack=cp.Variable(N,nonneg=True)
            initial_temperature=cp.Parameter()
            outdoor_parameter=cp.Parameter(N)
            price_parameter=cp.Parameter(N,nonneg=True)
            lower_parameter=cp.Parameter(N)
            upper_parameter=cp.Parameter(N)
            constraints=[T[0]==initial_temperature,
                T[1:]==(1-b)*T[:-1]+b*outdoor_parameter+h*P,
                P>=0,P<=pmax,
                T[1:]+slack>=lower_parameter,T[1:]<=upper_parameter]
            objective=dt*cp.sum(cp.multiply(price_parameter,P)+gamma*slack)
            problem=cp.Problem(cp.Minimize(objective),constraints)

            measurements=[20.]
            records=[]
            for k in range(M):
                # 1. Read the stored measurement.
                measurement=measurements[-1]
                origin=times[k]

                # 2. Gather information available for this plan.
                nowcast=operation.loc[origin,'outdoor_temperature_c']
                future=forecast.loc[forecast.issue_time==origin].sort_values('lead_steps')
                horizon_times=pd.date_range(origin,periods=N,freq=pd.Timedelta(hours=dt))
                horizon=schedule.loc[horizon_times]

                # 3. Update each Parameter individually and solve.
                initial_temperature.value=measurement
                outdoor_parameter.value=np.r_[nowcast,future.outdoor_temperature_forecast_c]
                price_parameter.value=horizon.import_price_gbp_per_kwh.to_numpy()
                lower_parameter.value=horizon.comfort_min_c.to_numpy()
                upper_parameter.value=horizon.comfort_max_c.to_numpy()
                problem.solve(solver=solver,**options)

                # 4. Apply only the first planned action.
                action_kw=float(P.value[0])
                prediction=float(T.value[1])

                # 5. Advance the controlled reference and obtain its exact reading.
                actual_outdoor=operation.loc[origin,'outdoor_temperature_c']
                next_temperature=(1-b)*measurement+b*actual_outdoor+h*action_kw
                next_measurement=next_temperature
                measurements.append(next_measurement)
                records.append({'interval_start':origin,'measured_initial_c':measurement,
                    'power_kw':action_kw,'predicted_next_c':prediction,
                    'next_measurement_c':next_measurement})
                # 6. The next iteration starts from this stored measurement.
            return pd.DataFrame(records)

        simple_forecast_runs={}
        for case_name in ['C1 Forecast noise','C2 Forecast bias']:
            simple_forecast_runs[case_name]=simple_forecast_mpc(
                operation,model,CASES[case_name],WORKED_DAY)
            print(case_name)
            display(simple_forecast_runs[case_name].head(3).round(3))
        ''')
        md('simple-forecast-interpretation', r'''
        Identify the line that changes the plan's initial temperature and the
        line that selects the applied action. In C1 and C2 the first outdoor
        input is exact, so the next-temperature prediction agrees with the next
        measurement to solver precision. Forecast errors at later leads still
        change the heating plan and its first action. The next sections compare
        those effects with fixed operation over the full day.
        ''')

    elif kind == 'scenario':
        md('simple-scenario-text', r'''
        ### Worked example: follow stochastic MPC along one realisation

        Reuse the problem from Task H and the complete scenario-error vectors
        from Task G. The function below changes the five Parameters individually,
        solves directly and applies the common first action. With one zero-error
        scenario, the same code gives mean-forecast MPC. With 40 error vectors,
        it gives scenario MPC.

        At boundary k, compute the conditional mean from the previously observed
        weather error and add the planning scenarios:

        $$\widehat T^{(r)}_{o,k+j|k}=5+\rho^{j+1}e_{k-1}
          +\epsilon^{(r)}_j,\qquad j=0,\ldots,H-1.$$

        After choosing $P_k^{\mathrm{act}}$, the simulator reveals interval k's
        weather and the next exact indoor measurement:

        $$T_{o,k}=5+e_k,\qquad
        T^{\mathrm{meas}}_{k+1}=(1-b)T^{\mathrm{meas}}_k+b(5+e_k)+hP_k^{\mathrm{act}}.$$

        [The plan uses the known previous error $e_{k-1}$. The simulator uses
        $e_k$ after action selection; this value becomes available for the next
        forecast.] The upcoming interval is uncertain in this extension.

        ```text
        Store the initial reading and the initial previous-weather error.
        for each interval k:
            1. Read the stored indoor measurement.
            2. Update the mean forecast and add the complete scenario vectors.
            3. Update each Parameter and solve the shared-plan problem.
            4. Select its common first action.
            5. Realise weather, advance the reference and store its measurement.
            6. Store the observed weather error for the next forecast.
        ```

        Both policies experience the same sampled weather path. Their indoor
        measurements differ as their heating actions differ. Trace one path
        here; the following 200-path evaluation estimates the cost distributions.
        ''')
        code('simple-scenario', r'''
        def simple_scenario_mpc(model,scenario_errors,weather_errors,rho=.8,gamma=25.):
            scenario_count,horizon=scenario_errors.shape
            controller=make_scenario_controller(model,N=horizon,S=scenario_count,gamma=gamma)
            solver,options=solver_configuration()
            b=model['loss_coefficient_per_step']
            h=model['heat_coefficient_c_per_kw_step']*model['nominal_cop']
            measurements=[20.]
            previous_error=0.
            records=[]

            for k in range(len(weather_errors)):
                # 1. Read the stored indoor measurement.
                measurement=measurements[-1]

                # 2. Use past weather to form the forecast and complete scenarios.
                mean_weather=5.+rho**np.arange(1,horizon+1)*previous_error
                weather_scenarios=mean_weather[None,:]+scenario_errors

                # 3. Update each Parameter individually and solve Task H's problem.
                controller['initial'].value=measurement
                controller['outdoor'].value=weather_scenarios
                controller['price'].value=np.full(horizon,.30)
                controller['lower'].value=np.full(horizon,20.)
                controller['upper'].value=np.full(horizon,23.)
                controller['problem'].solve(solver=solver,**options)

                # 4. Select the common first action.
                action_kw=float(controller['P'].value[0])

                # 5. Realise weather, advance the reference and store its reading.
                actual_outdoor=5.+weather_errors[k]
                next_measurement=(1-b)*measurement+b*actual_outdoor+h*action_kw
                measurements.append(next_measurement)
                records.append({'step':k,'measured_initial_c':measurement,
                    'forecast_current_c':mean_weather[0],'actual_outdoor_c':actual_outdoor,
                    'power_kw':action_kw,'next_measurement_c':next_measurement})

                # 6. Use this observed weather error at the next origin.
                previous_error=weather_errors[k]
            return pd.DataFrame(records)

        simple_weather_errors=np.random.default_rng(EVALUATION_SEED).multivariate_normal(
            np.zeros(REPORTING_STEPS),weather_covariance,size=1)[0]
        simple_scenario_runs={}
        for label,errors in [('Mean-forecast MPC',np.zeros((1,HORIZON))),
                             ('Scenario MPC',sampled_errors)]:
            simple_scenario_runs[label]=simple_scenario_mpc(model,errors,simple_weather_errors,RHO,gamma)
            print(label)
            display(simple_scenario_runs[label].head(3).round(3))
        ''')
        code('simple-scenario-plot', r'''
        fig,axes=plt.subplots(1,2,figsize=(12.5,3.5))
        boundaries=np.arange(REPORTING_STEPS+1)*dt
        for label,rows in simple_scenario_runs.items():
            axes[0].plot(boundaries,np.r_[20.,rows.next_measurement_c],label=label)
            axes[1].stairs(rows.power_kw,boundaries,label=label)
        axes[0].axhline(20.,color='.4',linestyle='--',label='Lower comfort bound')
        axes[0].set(ylabel='Measured indoor temperature (°C)',xlabel='Elapsed time (h)')
        axes[1].set(ylabel='Applied electrical heating (kW)',xlabel='Elapsed time (h)')
        axes[0].legend(fontsize=9);axes[1].legend(fontsize=9)
        fig.suptitle('Two MPC policies on the same sampled weather realisation')
        fig.tight_layout();plt.show();plt.close(fig)
        ''')
    return cells
