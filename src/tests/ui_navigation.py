"""Map historical behavioral checks into the consolidated five-workspace UI."""
def navigate(app,page):
    main={'Simulation':'Mission Control','Controller comparison':'Model Evaluation','Experiment lab':'Model Evaluation','World Model':'Predictive Planning','Settings':'Diagnostics'}.get(page,page)
    app.sidebar.radio[0].set_value(main).run(timeout=30)
    choices={'Simulation':('Mission view','Recorded replay'),'Controller comparison':('Evaluation view','Compatible comparisons'),
        'Experiment lab':('Evaluation view','Failure replay'),'World Model':('Planning view','Model forecasts'),'Settings':('Diagnostics view','Display settings')}
    if page in choices:
        label,value=choices[page];next(r for r in app.radio if r.label==label).set_value(value).run(timeout=30)
    return app
