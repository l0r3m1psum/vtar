"""Python ports of the TIR passes used by VTA that were removed from upstream
TVM (they used to live in src/tir/transforms of the old TVM, and were restored
in the vtar branch of the TVM submodule up to v0.20):

  * LiftAttrScope (lift_attr_scope.cc)
  * CoProcSync (coproc_sync.cc)
  * InjectCopyIntrin (inject_copy_intrin.cc)

The ports follow the C++ code closely (same traversal order, same node
identities) so that they produce exactly the same TIR.
"""
from typing import Callable, Dict, List, Optional, Set, Tuple

import tvm
from tvm import ir, tir

# Statement helpers ############################################################
#
# A minimal statement level visitor/mutator that works with every TVM version
# used by vtar (tir.functor.PyStmtExprMutator only exists in newer ones). Only
# statements are visited, the expressions are left untouched.

def _span(node):
	"""The span of a node (not exposed by every node in newer TVM versions)."""
	return getattr(node, "span", None)

def _body_stmts(stmt: tir.Stmt) -> List[tir.Stmt]:
	"""The direct sub-statements of stmt (in visiting order)."""
	if isinstance(stmt, tir.SeqStmt):
		return list(stmt.seq)
	if isinstance(stmt, tir.IfThenElse):
		return [stmt.then_case] + ([stmt.else_case] if stmt.else_case is not None else [])
	if isinstance(stmt, (tir.AttrStmt, tir.For, tir.Allocate, tir.AllocateConst,
			tir.DeclBuffer, tir.LetStmt, tir.AssertStmt, tir.While, tir.BufferRealize)):
		return [stmt.body]
	return []

def _with_body(stmt: tir.Stmt, body: tir.Stmt) -> tir.Stmt:
	"""Like the C++ CopyOnWrite of the body of stmt (returns stmt itself if the
	body is the same)."""
	if body.same_as(stmt.body):
		return stmt
	if isinstance(stmt, tir.AttrStmt):
		return tir.AttrStmt(stmt.node, stmt.attr_key, stmt.value, body, _span(stmt))
	if isinstance(stmt, tir.For):
		return tir.For(stmt.loop_var, stmt.min, stmt.extent, stmt.kind, body,
			stmt.thread_binding, stmt.annotations, span=_span(stmt))
	if isinstance(stmt, tir.Allocate):
		return tir.Allocate(stmt.buffer_var, stmt.dtype, stmt.extents, stmt.condition,
			body, stmt.annotations, _span(stmt))
	if isinstance(stmt, tir.AllocateConst):
		return tir.AllocateConst(stmt.buffer_var, stmt.dtype, stmt.extents,
			stmt.data if stmt.data is not None else stmt.irmod_storage_idx, body,
			stmt.annotations, _span(stmt))
	if isinstance(stmt, tir.DeclBuffer):
		return tir.DeclBuffer(stmt.buffer, body, _span(stmt))
	if isinstance(stmt, tir.LetStmt):
		return tir.LetStmt(stmt.var, stmt.value, body, _span(stmt))
	if isinstance(stmt, tir.AssertStmt):
		return tir.AssertStmt(stmt.condition, stmt.message, body, _span(stmt))
	if isinstance(stmt, tir.While):
		return tir.While(stmt.condition, body, _span(stmt))
	if isinstance(stmt, tir.BufferRealize):
		return tir.BufferRealize(stmt.buffer, stmt.bounds, stmt.condition, body, _span(stmt))
	raise TypeError("Unsupported statement %s" % type(stmt))

def _flatten(*args) -> tir.Stmt:
	"""tir::SeqStmt::Flatten: concatenates statements and sequences of
	statements, removing nested SeqStmt and Evaluate(0) no-ops."""
	seq: List[tir.Stmt] = []
	def add(x):
		if x is None:
			return
		if isinstance(x, (list, tuple, ir.container.Array)):
			for y in x:
				add(y)
		elif isinstance(x, tir.SeqStmt):
			add(list(x.seq))
		elif (isinstance(x, tir.Evaluate) and isinstance(x.value, tir.IntImm)
				and x.value.value == 0):
			return
		else:
			seq.append(x)
	for a in args:
		add(a)
	if not seq:
		return tir.Evaluate(0)
	if len(seq) == 1:
		return seq[0]
	if len(args) == 1 and isinstance(args[0], tir.SeqStmt):
		original = args[0]
		if len(original.seq) == len(seq) and all(a.same_as(b) for a, b in zip(original.seq, seq)):
			return original
	return tir.SeqStmt(seq)

def _mutate_seq_list(op: tir.SeqStmt, fmutate: Callable[[tir.Stmt], tir.Stmt],
		flatten_before_visit: bool) -> Tuple[tir.Stmt, List[tir.Stmt]]:
	"""StmtMutator::VisitSeqStmt_, also returns the list of mutated children.

	NOTE: the C++ code assigns the children to the node directly, hence a child
	that becomes a SeqStmt stays nested, the Python constructor of SeqStmt
	flattens it instead (which prints the same TIR). Use the returned list to
	index the children like the C++ code does."""
	seq = list(op.seq)
	if flatten_before_visit and any(isinstance(s, tir.SeqStmt) for s in seq):
		flat: List[tir.Stmt] = []
		def add(s):
			if isinstance(s, tir.SeqStmt):
				for t in s.seq:
					add(t)
			elif not (isinstance(s, tir.Evaluate) and isinstance(s.value, tir.IntImm) and s.value.value == 0):
				flat.append(s)
		add(op)
		seq = flat
	new_seq = [fmutate(s) for s in seq]
	if len(new_seq) == len(op.seq) and all(a.same_as(b) for a, b in zip(new_seq, op.seq)):
		return op, new_seq
	if len(new_seq) == 1:
		return new_seq[0], new_seq
	return tir.SeqStmt(new_seq), new_seq

def _mutate_seq(op: tir.SeqStmt, fmutate: Callable[[tir.Stmt], tir.Stmt],
		flatten_before_visit: bool) -> tir.Stmt:
	return _mutate_seq_list(op, fmutate, flatten_before_visit)[0]

def _mutate_children(stmt: tir.Stmt, visit: Callable[[tir.Stmt], tir.Stmt]) -> tir.Stmt:
	"""The default StmtMutator behaviour: visit the sub-statements."""
	if isinstance(stmt, tir.SeqStmt):
		return _mutate_seq(stmt, visit, False)
	if isinstance(stmt, tir.IfThenElse):
		then_case = visit(stmt.then_case)
		else_case = visit(stmt.else_case) if stmt.else_case is not None else None
		if then_case.same_as(stmt.then_case) and (
				else_case is None or else_case.same_as(stmt.else_case)):
			return stmt
		return tir.IfThenElse(stmt.condition, then_case, else_case, _span(stmt))
	subs = _body_stmts(stmt)
	if not subs:
		return stmt
	return _with_body(stmt, visit(stmt.body))

def _same_value(a: Optional[tir.PrimExpr], b: Optional[tir.PrimExpr]) -> bool:
	"""ValueSame of lift_attr_scope.cc"""
	if a is None or b is None:
		return a is None and b is None and False
	if a.same_as(b):
		return True
	if type(a) is not type(b) or a.dtype != b.dtype:
		return False
	if isinstance(a, tir.IntImm):
		return a.value == b.value
	return False

def _same_node(a, b) -> bool:
	if a is None or b is None:
		return a is None and b is None
	return a.same_as(b)

# LiftAttrScope ################################################################

class _AttrScopeLifter:
	def __init__(self, attr_key: str):
		self.attr_key = attr_key
		self.attr_node = None
		self.attr_value = None

	def lift(self, stmt: tir.Stmt) -> tir.Stmt:
		stmt = self.visit(stmt)
		if self.attr_node is not None:
			stmt = tir.AttrStmt(self.attr_node, self.attr_key, self.attr_value, stmt)
		return stmt

	def visit(self, stmt: tir.Stmt) -> tir.Stmt:
		if isinstance(stmt, tir.Allocate):
			stmt = _mutate_children(stmt, self.visit)
			if self.attr_node is not None:
				body = tir.AttrStmt(self.attr_node, self.attr_key, self.attr_value, stmt.body)
				self.attr_node = None
				self.attr_value = None
				# NOTE: as in the C++ code the annotations are dropped.
				return tir.Allocate(stmt.buffer_var, stmt.dtype, stmt.extents, stmt.condition, body)
			return stmt
		if isinstance(stmt, tir.AttrStmt):
			if stmt.attr_key == self.attr_key:
				self.attr_node = stmt.node
				self.attr_value = stmt.value
				return stmt.body
			return _mutate_children(stmt, self.visit)
		if isinstance(stmt, tir.SeqStmt):
			return self._visit_seq(stmt)
		if isinstance(stmt, tir.IfThenElse):
			return self._visit_if(stmt)
		if isinstance(stmt, tir.While):
			raise ValueError("While not supported in LiftAttrScope.")
		return _mutate_children(stmt, self.visit)

	def _visit_seq(self, op: tir.SeqStmt) -> tir.Stmt:
		attr_node = []
		attr_value = []
		def fmutate(s):
			self.attr_node = None
			self.attr_value = None
			ret = self.visit(s)
			attr_node.append(self.attr_node)
			attr_value.append(self.attr_value)
			return ret
		ret, new_seq = _mutate_seq_list(op, fmutate, True)
		if len(attr_node) == 0:
			return ret
		reorg = []
		begin = 0
		while begin < len(attr_node):
			end = begin + 1
			while (end < len(attr_node) and _same_node(attr_node[end], attr_node[begin])
					and _value_same_or_both_undefined(attr_value[end], attr_value[begin])):
				end += 1
			if begin == 0 and end == len(attr_node):
				self.attr_node = attr_node[0]
				self.attr_value = attr_value[0]
				return ret
			stmt = _flatten(new_seq[begin:end])
			if attr_node[begin] is not None:
				stmt = tir.AttrStmt(attr_node[begin], self.attr_key, attr_value[begin], stmt)
			reorg.append(stmt)
			begin = end
		self.attr_node = None
		self.attr_value = None
		return _flatten(reorg)

	def _visit_if(self, op: tir.IfThenElse) -> tir.Stmt:
		if op.else_case is None:
			return _mutate_children(op, self.visit)
		then_case = self.visit(op.then_case)
		first_node, self.attr_node = self.attr_node, None
		first_value, self.attr_value = self.attr_value, None
		else_case = self.visit(op.else_case)
		if (self.attr_node is not None and self.attr_value is not None
				and first_node is not None and first_value is not None
				and self.attr_node.same_as(first_node)
				and _same_value(self.attr_value, first_value)):
			if then_case.same_as(op.then_case) and else_case.same_as(op.else_case):
				return op
			return tir.IfThenElse(op.condition, then_case, else_case)
		if first_node is not None:
			then_case = tir.AttrStmt(first_node, self.attr_key, first_value, then_case)
		if self.attr_node is not None:
			else_case = tir.AttrStmt(self.attr_node, self.attr_key, self.attr_value, else_case)
			self.attr_node = None
			self.attr_value = None
		if then_case.same_as(op.then_case) and else_case.same_as(op.else_case):
			return op
		return tir.IfThenElse(op.condition, then_case, else_case)

def _value_same_or_both_undefined(a, b) -> bool:
	# In the C++ code attr_node[end].same_as(attr_node[begin]) is true for two
	# undefined nodes and ValueSame(undefined, undefined) is true because
	# a.same_as(b).
	if a is None and b is None:
		return True
	return _same_value(a, b)

def LiftAttrScope(attr_key: str) -> tir.transform.PrimFuncPass:
	"""Lift the AttrStmt with attr_key to the outer scope if all the
	statements of a sequence have it."""
	def pass_func(func: tir.PrimFunc, mod: ir.IRModule, ctx: ir.transform.PassContext) -> tir.PrimFunc:
		# Nothing to lift (e.g. the CPU functions, some of them have While loops
		# that the lifter does not support, like the C++ one).
		found = []
		tir.stmt_functor.post_order_visit(func.body, lambda n: found.append(1)
			if isinstance(n, tir.AttrStmt) and n.attr_key == attr_key else None)
		if not found:
			return func
		return func.with_body(_AttrScopeLifter(attr_key).lift(func.body))
	return tir.transform.prim_func_pass(pass_func, opt_level=0, name="tir.vta.LiftAttrScope")

# CoProcSync ###################################################################

def _stmt_exprs(stmt: tir.Stmt) -> list:
	"""The expressions directly held by a statement (what StmtExprVisitor
	visits besides the sub-statements)."""
	if isinstance(stmt, tir.For):
		return [stmt.min, stmt.extent]
	if isinstance(stmt, (tir.AttrStmt, tir.LetStmt)):
		return [stmt.value] if isinstance(stmt.value, tir.PrimExpr) else []
	if isinstance(stmt, (tir.IfThenElse, tir.While)):
		return [stmt.condition]
	if isinstance(stmt, tir.Allocate):
		return list(stmt.extents) + [stmt.condition]
	if isinstance(stmt, tir.AssertStmt):
		return [stmt.condition, stmt.message]
	if isinstance(stmt, tir.Evaluate):
		return [stmt.value]
	if isinstance(stmt, tir.BufferStore):
		return [stmt.value] + list(stmt.indices)
	return []

_ACCESS_PTR = tvm.ir.Op.get("tir.tvm_access_ptr")
_STORAGE_SYNC = tvm.ir.Op.get("tir.tvm_storage_sync")

class _CoProcTouchedBuffer:
	"""Finds the buffers touched inside and outside the coproc_scope."""
	def __init__(self):
		self.normal: Set[tir.Var] = set()
		self.coproc: Set[tir.Var] = set()
		self.coproc_axis = []
		self.has_storage_sync = False
		self.in_scope = False

	def _touch(self, var):
		(self.coproc if self.in_scope else self.normal).add(var)

	def _visit_expr(self, expr):
		def f(e):
			if isinstance(e, tir.BufferLoad):
				self._touch(e.buffer.data)
			elif isinstance(e, tir.Call) and isinstance(e.op, ir.Op):
				if e.op.same_as(_ACCESS_PTR):
					self._touch(e.args[1])
				elif e.op.same_as(_STORAGE_SYNC):
					self.has_storage_sync = True
		tir.stmt_functor.post_order_visit(expr, f)

	def visit(self, stmt: tir.Stmt):
		if isinstance(stmt, tir.BufferStore):
			self._touch(stmt.buffer.data)
		for e in _stmt_exprs(stmt):
			self._visit_expr(e)
		if isinstance(stmt, tir.AttrStmt) and stmt.attr_key == "coproc_scope" and not self.in_scope:
			self.in_scope = True
			if not any(stmt.node.same_as(iv) for iv in self.coproc_axis):
				self.coproc_axis.append(stmt.node)
			self.visit(stmt.body)
			self.in_scope = False
			return
		for s in _body_stmts(stmt):
			self.visit(s)

class _SyncState:
	def __init__(self):
		self.clear()

	def clear(self):
		self.node = None
		self.enter_ctx: List[int] = [] # used as ordered sets
		self.exit_ctx: List[int] = []
		self.enter_pop: List[Tuple[int, int]] = []
		self.exit_push: List[Tuple[int, int]] = []

	def copy(self) -> "_SyncState":
		res = _SyncState()
		res.node = self.node
		res.enter_ctx = list(self.enter_ctx)
		res.exit_ctx = list(self.exit_ctx)
		res.enter_pop = list(self.enter_pop)
		res.exit_push = list(self.exit_push)
		return res

def _set_insert(s: List[int], values):
	for v in values:
		if v not in s:
			s.append(v)

class _CoProcInstDepDetector:
	def __init__(self, coproc_axis, coproc_name: str):
		self.coproc_axis = coproc_axis
		self.push_op = tvm.ir.Op.get("tir." + coproc_name + ".coproc_dep_push")
		self.pop_op = tvm.ir.Op.get("tir." + coproc_name + ".coproc_dep_pop")
		self.insert_before: Dict[tir.Stmt, List[tir.Stmt]] = {}
		self.insert_after: Dict[tir.Stmt, List[tir.Stmt]] = {}
		self.first_state = _SyncState()
		self.last_state = _SyncState()
		self.curr_state = _SyncState()

	def plan(self, stmt: tir.Stmt):
		self.visit(stmt)
		if self.last_state.node is not None:
			self._match_fix_enter_pop(self.first_state)
			self._match_fix_exit_push(self.last_state)

	def visit(self, stmt: tir.Stmt):
		if isinstance(stmt, tir.AttrStmt):
			if stmt.attr_key == "coproc_scope" and stmt.node.same_as(self.coproc_axis):
				assert isinstance(stmt.value, tir.IntImm)
				ctx_id = int(stmt.value.value)
				self.curr_state.clear()
				self.curr_state.node = stmt.body
				_set_insert(self.curr_state.enter_ctx, [ctx_id])
				_set_insert(self.curr_state.exit_ctx, [ctx_id])
				self._update_state()
			else:
				self.visit(stmt.body)
		elif isinstance(stmt, tir.For):
			temp_first, self.first_state = self.first_state, _SyncState()
			temp_last, self.last_state = self.last_state, _SyncState()
			self.visit(stmt.body)
			self.curr_state.clear()
			if self.last_state.node is not None:
				self.curr_state.node = stmt
				assert self.first_state.node is not None
				# loop carry dependency
				self._inject_sync(self.last_state, self.first_state,
					self.curr_state.exit_push, self.curr_state.enter_pop)
				self.curr_state.enter_ctx = list(self.first_state.enter_ctx)
				self.curr_state.exit_ctx = list(self.last_state.exit_ctx)
			self.first_state, self.last_state = temp_first, temp_last
			if self.curr_state.node is not None:
				self._update_state()
		elif isinstance(stmt, tir.IfThenElse):
			temp_first, self.first_state = self.first_state, _SyncState()
			temp_last, self.last_state = self.last_state, _SyncState()
			curr_state = _SyncState()
			self.visit(stmt.then_case)
			if self.last_state.node is not None:
				curr_state.node = stmt
				self._match_fix_enter_pop(self.first_state)
				self._match_fix_exit_push(self.last_state)
				_set_insert(curr_state.enter_ctx, self.first_state.enter_ctx)
				_set_insert(curr_state.exit_ctx, self.last_state.exit_ctx)
			self.first_state.clear()
			self.last_state.clear()
			if stmt.else_case is not None:
				self.visit(stmt.else_case)
				if self.last_state.node is not None:
					curr_state.node = stmt
					self._match_fix_enter_pop(self.first_state)
					self._match_fix_exit_push(self.last_state)
					_set_insert(curr_state.enter_ctx, self.first_state.enter_ctx)
					_set_insert(curr_state.exit_ctx, self.last_state.exit_ctx)
			self.first_state, self.last_state = temp_first, temp_last
			self.curr_state = curr_state
			if self.curr_state.node is not None:
				self._update_state()
		elif isinstance(stmt, tir.While):
			raise ValueError("While not supported in CoProcSync.")
		else:
			for s in _body_stmts(stmt):
				self.visit(s)

	def _inject_sync(self, prev: _SyncState, next: _SyncState,
			prev_exit_push: List[Tuple[int, int]], next_enter_pop: List[Tuple[int, int]]):
		prev_exit_push.clear()
		next_enter_pop.clear()
		# quick path
		if (len(prev.exit_push) == 0 and len(next.enter_pop) == 0
				and len(prev.exit_ctx) == 1 and len(next.enter_ctx) == 1):
			frm = prev.exit_ctx[0]
			to = next.enter_ctx[0]
			if frm != to:
				self.insert_after.setdefault(prev.node, []).append(self._make_push(frm, to))
				self.insert_before.setdefault(next.node, []).append(self._make_pop(frm, to))
				prev_exit_push.append((frm, to))
				next_enter_pop.append((frm, to))
			return
		# complicated path
		# NOTE: the C++ code iterates std::unordered_set<int> here, whose
		# order is unspecified, VTA has at most 3 contexts so sorting is an
		# approximation that only matters if this path is ever taken.
		vpush = list(prev.exit_push)
		vpop = list(next.enter_pop)
		pending = [(frm, to) for frm in prev.exit_ctx for to in next.enter_ctx if frm != to]
		prev_after = []
		next_before = []
		for p in pending:
			if p not in prev.exit_push:
				vpush.append(p)
				prev_after.append(self._make_push(*p))
			if p not in next.enter_pop:
				vpop.append(p)
				next_before.append(self._make_pop(*p))
		for p in vpush:
			if p not in vpop:
				prev_after.append(self._make_pop(*p))
			else:
				prev_exit_push.append(p)
		for p in vpop:
			if p not in vpush:
				next_before.append(self._make_push(*p))
			else:
				next_enter_pop.append(p)
		if prev_after:
			self.insert_after.setdefault(prev.node, []).extend(prev_after)
		if next_before:
			self.insert_before.setdefault(next.node, []).extend(next_before)

	def _match_fix_enter_pop(self, state: _SyncState):
		if not state.enter_pop:
			return
		vec = self.insert_before.setdefault(state.node, [])
		for p in state.enter_pop:
			vec.append(self._make_push(*p))

	def _match_fix_exit_push(self, state: _SyncState):
		if not state.exit_push:
			return
		vec = self.insert_after.setdefault(state.node, [])
		for p in state.exit_push:
			vec.append(self._make_pop(*p))

	def _update_state(self):
		if self.last_state.node is not None:
			self._inject_sync(self.last_state, self.curr_state, [], [])
			self.last_state, self.curr_state = self.curr_state, self.last_state
		else:
			assert self.first_state.node is None
			self.first_state = self.curr_state.copy()
			self.last_state = self.curr_state.copy()

	def _make_push(self, frm: int, to: int) -> tir.Stmt:
		return tir.Evaluate(tir.Call("int32", self.push_op, [tir.const(frm, "int32"), tir.const(to, "int32")]))

	def _make_pop(self, frm: int, to: int) -> tir.Stmt:
		return tir.Evaluate(tir.Call("int32", self.pop_op, [tir.const(frm, "int32"), tir.const(to, "int32")]))

class _CoProcSyncInserter:
	def __init__(self):
		self.insert_before: Dict[tir.Stmt, List[tir.Stmt]] = {}
		self.insert_after: Dict[tir.Stmt, List[tir.Stmt]] = {}

	def insert(self, stmt: tir.Stmt) -> tir.Stmt:
		touched = _CoProcTouchedBuffer()
		touched.visit(stmt)
		if not touched.coproc_axis:
			return stmt
		assert len(touched.coproc_axis) == 1
		coproc_axis = touched.coproc_axis[0]
		coproc_name = coproc_axis.var.name
		both = touched.normal & touched.coproc
		if both or touched.has_storage_sync:
			# The C++ CoProcSyncPlanner and CoProcBarrierDetector (built on
			# StorageAccessVisitor) would place coproc_sync and read/write
			# barriers around the accesses to these buffers. This never happens
			# with the VTA schedules, hence it is not ported.
			raise NotImplementedError(
				"CoProcSync: buffers accessed both inside and outside the coproc_scope (%s)"
				" are not supported" % ", ".join(sorted(v.name for v in both)))
		# Without such buffers the synchronization planner has nothing to
		# synchronize and adds a single coproc_sync at the end, the barrier
		# detectors add nothing.
		self.insert_after.setdefault(stmt, []).append(
			tir.Evaluate(tir.Call("int32", tvm.ir.Op.get("tir." + coproc_name + ".coproc_sync"), [])))
		detector = _CoProcInstDepDetector(coproc_axis, coproc_name)
		detector.plan(stmt)
		for k, v in detector.insert_before.items():
			self.insert_before.setdefault(k, []).extend(v)
		for k, v in detector.insert_after.items():
			self.insert_after.setdefault(k, []).extend(v)
		return self.visit(stmt)

	def visit(self, stmt: tir.Stmt) -> tir.Stmt:
		before = self.insert_before.get(stmt, [])
		after = self.insert_after.get(stmt, [])
		new_stmt = _mutate_children(stmt, self.visit)
		return _flatten(before, new_stmt, after)

def CoProcSync() -> tir.transform.PrimFuncPass:
	"""Inserts the coproc_(dep_push|dep_pop|sync) between the coproc_scope of
	the different VTA modules (load, compute, store)."""
	def pass_func(func: tir.PrimFunc, mod: ir.IRModule, ctx: ir.transform.PassContext) -> tir.PrimFunc:
		return func.with_body(_CoProcSyncInserter().insert(func.body))
	return tir.transform.prim_func_pass(pass_func, opt_level=0, name="tir.vta.CoProcSync")

# InjectCopyIntrin #############################################################

_IF_THEN_ELSE = tvm.ir.Op.get("tir.if_then_else")

def _copy_buffer(buf: tir.Buffer, shape, strides, elem_offset) -> tir.Buffer:
	"""Buffer::CopyOnWrite with a new shape, strides and elem_offset."""
	# The FFI constructor takes the buffer type as a string (kAutoBroadcast is 2).
	buffer_type = "auto_broadcast" if int(buf.buffer_type) == 2 else ""
	return tir._ffi_api.Buffer(buf.data, buf.dtype, shape, strides, elem_offset,
		buf.name, buf.data_alignment, buf.offset_factor, buffer_type,
		buf.axis_separators, _span(buf))

class _CopyIntrinInjector:
	def __init__(self, pragma_key: str, flower_copy_fromto):
		self.pragma_key = pragma_key
		self.flower_copy_fromto = flower_copy_fromto
		self.analyzer = tvm.arith.Analyzer()

	def visit(self, stmt: tir.Stmt) -> tir.Stmt:
		if isinstance(stmt, tir.AttrStmt) and stmt.attr_key == self.pragma_key:
			return self._match(stmt.body, "The body is %s" % stmt.body)
		if isinstance(stmt, tir.For) and self.pragma_key in stmt.annotations:
			return self._match(stmt, "The loop is %s" % stmt)
		return _mutate_children(stmt, self.visit)

	def _match(self, stmt: tir.Stmt, where: str) -> tir.Stmt:
		ret, error = self._match_copy_pattern(stmt)
		if ret is None:
			raise ValueError("Cannot match copy pattern. The error is %s %s" % (error, where))
		return ret

	def _match_copy_pattern(self, stmt: tir.Stmt):
		body = stmt
		loops = []
		while isinstance(body, tir.For):
			if not (isinstance(body.min, tir.IntImm) and body.min.value == 0):
				return None, "the 'min' value of body 'ForNode' is not 0."
			loops.append(body)
			body = body.body
		if not isinstance(body, tir.BufferStore):
			return None, "the body is not a 'BufferStoreNode'"
		store = body
		value = store.value
		has_cond = False
		if isinstance(value, tir.Call) and isinstance(value.op, ir.Op) and value.op.same_as(_IF_THEN_ELSE):
			has_cond = True
			sel_cond, sel_true_value, sel_false_value = value.args
		elif isinstance(value, tir.Select):
			has_cond = True
			sel_cond, sel_true_value, sel_false_value = value.condition, value.true_value, value.false_value
		load = value if isinstance(value, tir.BufferLoad) else None
		if len(loops) == 0:
			assert not has_cond
		if has_cond:
			load = sel_true_value if isinstance(sel_true_value, tir.BufferLoad) else None
		if isinstance(value, tir.Cast):
			load = value.value if isinstance(value.value, tir.BufferLoad) else None
		if load is None:
			return None, "the 'BufferLoadNode' of body is a nullptr."
		if tvm.DataType(load.dtype).lanes != 1:
			return None, "vector load"
		loop_vars = [op.loop_var for op in loops]
		assert len(store.indices) == 1 and len(load.indices) == 1, (
			"InjectCopyIntrin expects flat 1-d buffers. Has FlattenBuffer been run?")
		store_strides = list(tvm.arith.detect_linear_equation(store.indices[0], loop_vars))
		load_strides = list(tvm.arith.detect_linear_equation(load.indices[0], loop_vars))
		if len(load_strides) == 0 or len(store_strides) == 0:
			return None, "the indices are not linear in the loop variables"
		n = len(loop_vars)
		dst_shape = [tir.const(1, "int32")] if n == 0 else [op.extent for op in loops]
		src_shape = list(dst_shape)
		pad_before = []
		pad_after = []
		pad_value = None
		src_elem_offset = load_strides[n]
		if has_cond:
			clip_bound = list(tvm.arith.detect_clip_bound(sel_cond, loop_vars))
			pad_value = sel_false_value
			if len(clip_bound) == 0:
				return None, "the size of clip bound is 0."
			assert len(src_shape) == n and len(clip_bound) == 2 * n
			for i in range(len(src_shape)):
				min_value = clip_bound[2 * i]
				max_value = clip_bound[2 * i + 1]
				t = loop_vars[i].dtype
				svalue = src_shape[i]
				if min_value is not None:
					pbefore = self.analyzer.simplify(tir.Max(min_value, tir.const(0, t)))
					src_elem_offset = src_elem_offset + pbefore * load_strides[i]
					svalue = svalue - pbefore
					pad_before.append(pbefore)
				else:
					pad_before.append(tir.const(0, t))
				if max_value is not None:
					pafter = self.analyzer.simplify(
						tir.max(loops[i].extent - max_value - tir.const(1, t), tir.const(0, t)))
					svalue = svalue - pafter
					pad_after.append(pafter)
				else:
					pad_after.append(tir.const(0, t))
				src_shape[i] = self.analyzer.simplify(svalue)
			src_elem_offset = self.analyzer.simplify(src_elem_offset)
		assert len(load_strides) == len(store_strides) == n + 1
		src_strides = load_strides[:n]
		dst_strides = store_strides[:n]
		if n == 0:
			src_strides.append(tir.const(1, "int32"))
			dst_strides.append(tir.const(1, "int32"))
		dst = _copy_buffer(store.buffer, dst_shape, dst_strides, store_strides[n])
		src = _copy_buffer(load.buffer, src_shape, src_strides, src_elem_offset)
		out = self.flower_copy_fromto(src, dst, pad_before, pad_after, pad_value)
		if out is None:
			return None, "flower function did not return correct stmt"
		return out, None

def InjectCopyIntrin(pragma_key: str, flower_copy_fromto) -> tir.transform.PrimFuncPass:
	"""Replaces the copy loop nests annotated with pragma_key (as an AttrStmt
	or a loop annotation) with the statement returned by
	flower_copy_fromto(src, dst, pad_before, pad_after, pad_value)."""
	def pass_func(func: tir.PrimFunc, mod: ir.IRModule, ctx: ir.transform.PassContext) -> tir.PrimFunc:
		return func.with_body(_CopyIntrinInjector(pragma_key, flower_copy_fromto).visit(func.body))
	return tir.transform.prim_func_pass(pass_func, opt_level=0, name="tir.vta.InjectCopyIntrin")
