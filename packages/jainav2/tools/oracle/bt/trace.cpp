// Oracle for jainav2.bt: loads a BT.CPP XML file, ticks it and prints every status change as JSON.
// Usage: trace file.xml > file.json. Root attributes read here: ticks, halt_after, exactly, init (script run before ticking), pre_N (script run before tick N).
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <map>
#include <sstream>

#include "behaviortree_cpp/bt_factory.h"
#include "behaviortree_cpp/xml_parsing.h"
#include "tinyxml2.h"

using namespace BT;

static std::vector<std::string> splitPlan(const std::string& plan)
{
  std::vector<std::string> out;
  std::stringstream ss(plan);
  std::string tok;
  while(std::getline(ss, tok, ','))
  {
    out.push_back(tok);
  }
  if(out.empty())
  {
    out.push_back("S");
  }
  return out;
}

static NodeStatus tokenStatus(const std::string& tok)
{
  if(tok == "R")
    return NodeStatus::RUNNING;
  if(tok == "F")
    return NodeStatus::FAILURE;
  if(tok == "K")
    return NodeStatus::SKIPPED;
  return NodeStatus::SUCCESS;
}

class Plan : public StatefulActionNode
{
public:
  Plan(const std::string& name, const NodeConfig& config) : StatefulActionNode(name, config)
  {}
  static PortsList providedPorts()
  {
    return { InputPort<std::string>("plan", "S", "R running, S success, F failure, K skipped") };
  }
  NodeStatus onStart() override
  {
    idx_ = 0;
    return current();
  }
  NodeStatus onRunning() override
  {
    idx_++;
    return current();
  }
  void onHalted() override
  {}

private:
  NodeStatus current()
  {
    auto plan = splitPlan(getInput<std::string>("plan").value());
    return tokenStatus(plan[std::min(idx_, plan.size() - 1)]);
  }
  size_t idx_ = 0;
};

class Step : public SyncActionNode
{
public:
  Step(const std::string& name, const NodeConfig& config) : SyncActionNode(name, config)
  {}
  static PortsList providedPorts()
  {
    return { InputPort<std::string>("plan", std::string("S"), "plan tokens") };
  }
  NodeStatus tick() override
  {
    auto plan = splitPlan(getInput<std::string>("plan").value());
    return tokenStatus(plan[std::min(count_++, plan.size() - 1)]);
  }

private:
  size_t count_ = 0;
};

class Cond : public ConditionNode
{
public:
  Cond(const std::string& name, const NodeConfig& config) : ConditionNode(name, config)
  {}
  static PortsList providedPorts()
  {
    return { InputPort<std::string>("plan", std::string("S"), "plan tokens") };
  }
  NodeStatus tick() override
  {
    auto plan = splitPlan(getInput<std::string>("plan").value());
    return tokenStatus(plan[std::min(count_++, plan.size() - 1)]);
  }

private:
  size_t count_ = 0;
};

class Hold : public StatefulActionNode
{
public:
  Hold(const std::string& name, const NodeConfig& config) : StatefulActionNode(name, config)
  {}
  static PortsList providedPorts()
  {
    return {};
  }
  NodeStatus onStart() override
  {
    return NodeStatus::RUNNING;
  }
  NodeStatus onRunning() override
  {
    return NodeStatus::RUNNING;
  }
  void onHalted() override
  {}
};

class Say : public SyncActionNode
{
public:
  Say(const std::string& name, const NodeConfig& config) : SyncActionNode(name, config)
  {}
  static PortsList providedPorts()
  {
    return { InputPort<std::string>("message"), OutputPort<std::string>("echo") };
  }
  NodeStatus tick() override
  {
    auto message = getInput<std::string>("message");
    if(!message)
    {
      return NodeStatus::FAILURE;
    }
    setOutput("echo", message.value());
    return NodeStatus::SUCCESS;
  }
};

class Counter : public SyncActionNode
{
public:
  Counter(const std::string& name, const NodeConfig& config) : SyncActionNode(name, config)
  {}
  static PortsList providedPorts()
  {
    return { OutputPort<int>("value") };
  }
  NodeStatus tick() override
  {
    setOutput("value", ++count_);
    return NodeStatus::SUCCESS;
  }

private:
  int count_ = 0;
};

class AddInts : public SyncActionNode
{
public:
  AddInts(const std::string& name, const NodeConfig& config) : SyncActionNode(name, config)
  {}
  static PortsList providedPorts()
  {
    return { InputPort<int>("a"), InputPort<int>("b", 10, "second operand"), OutputPort<int>("sum") };
  }
  NodeStatus tick() override
  {
    auto a = getInput<int>("a");
    auto b = getInput<int>("b");
    if(!a || !b)
    {
      return NodeStatus::FAILURE;
    }
    setOutput("sum", a.value() + b.value());
    return NodeStatus::SUCCESS;
  }
};

class CheckInt : public ConditionNode
{
public:
  CheckInt(const std::string& name, const NodeConfig& config) : ConditionNode(name, config)
  {}
  static PortsList providedPorts()
  {
    return { InputPort<int>("value"), InputPort<int>("expected", 0, "") };
  }
  NodeStatus tick() override
  {
    auto v = getInput<int>("value");
    auto e = getInput<int>("expected");
    if(!v || !e)
    {
      return NodeStatus::FAILURE;
    }
    return v.value() == e.value() ? NodeStatus::SUCCESS : NodeStatus::FAILURE;
  }
};

class Concat : public SyncActionNode
{
public:
  Concat(const std::string& name, const NodeConfig& config) : SyncActionNode(name, config)
  {}
  static PortsList providedPorts()
  {
    return { InputPort<std::string>("a"), InputPort<std::string>("b", std::string("-"), "second part"), OutputPort<std::string>("out") };
  }
  NodeStatus tick() override
  {
    auto a = getInput<std::string>("a");
    auto b = getInput<std::string>("b");
    if(!a || !b)
    {
      return NodeStatus::FAILURE;
    }
    setOutput("out", a.value() + b.value());
    return NodeStatus::SUCCESS;
  }
};

class SumList : public SyncActionNode
{
public:
  SumList(const std::string& name, const NodeConfig& config) : SyncActionNode(name, config)
  {}
  static PortsList providedPorts()
  {
    return { InputPort<std::vector<int>>("values"), OutputPort<int>("total") };
  }
  NodeStatus tick() override
  {
    auto values = getInput<std::vector<int>>("values");
    if(!values)
    {
      return NodeStatus::FAILURE;
    }
    int total = 0;
    for(int v : values.value())
    {
      total += v;
    }
    setOutput("total", total);
    return NodeStatus::SUCCESS;
  }
};

class Scale : public SyncActionNode
{
public:
  Scale(const std::string& name, const NodeConfig& config) : SyncActionNode(name, config)
  {}
  static PortsList providedPorts()
  {
    return { InputPort<double>("x"), InputPort<double>("k", 2.0, "factor"), OutputPort<double>("y") };
  }
  NodeStatus tick() override
  {
    auto x = getInput<double>("x");
    auto k = getInput<double>("k");
    if(!x || !k)
    {
      return NodeStatus::FAILURE;
    }
    setOutput("y", x.value() * k.value());
    return NodeStatus::SUCCESS;
  }
};

class Toggle : public SyncActionNode
{
public:
  Toggle(const std::string& name, const NodeConfig& config) : SyncActionNode(name, config)
  {}
  static PortsList providedPorts()
  {
    return { OutputPort<bool>("flag") };
  }
  NodeStatus tick() override
  {
    state_ = !state_;
    setOutput("flag", state_);
    return NodeStatus::SUCCESS;
  }

private:
  bool state_ = false;
};

static std::string quote(const std::string& s)
{
  std::string out = "\"";
  for(char c : s)
  {
    if(c == '"' || c == '\\')
    {
      out += '\\';
    }
    if(c == '\n')
    {
      out += "\\n";
      continue;
    }
    out += c;
  }
  return out + "\"";
}

static std::string dumpBlackboard(const Blackboard::Ptr& bb)
{
  auto keys = bb->getKeyNames();
  std::sort(keys.begin(), keys.end());
  std::string out = "{";
  bool first = true;
  for(const auto& key : keys)
  {
    auto entry = bb->getEntry(key);
    if(!entry)
    {
      continue;
    }
    std::string val;
    const Any& any = entry->value;
    char buf[64];
    if(any.empty())
    {
      val = "{\"t\":\"empty\"}";
    }
    else if(any.isString())
    {
      val = "{\"t\":\"str\",\"v\":" + quote(any.cast<std::string>()) + "}";
    }
    else if(any.type() == typeid(bool))
    {
      val = std::string("{\"t\":\"bool\",\"v\":") + (any.cast<bool>() ? "true" : "false") + "}";
    }
    else if(any.isIntegral())
    {
      val = "{\"t\":\"int\",\"v\":" + std::to_string(any.cast<int64_t>()) + "}";
    }
    else if(any.isNumber())
    {
      snprintf(buf, sizeof buf, "%.9g", any.cast<double>());
      val = std::string("{\"t\":\"real\",\"v\":") + buf + "}";
    }
    else
    {
      val = "{\"t\":\"other\"}";
    }
    out += std::string(first ? "" : ",") + quote(key) + ":" + val;
    first = false;
  }
  return out + "}";
}

int main(int argc, char** argv)
{
  if(argc < 2)
  {
    std::cerr << "usage: trace file.xml\n";
    return 2;
  }
  tinyxml2::XMLDocument doc;
  doc.LoadFile(argv[1]);
  int ticks = 5;
  int halt_after = -1;
  bool exactly = false;
  if(auto* root = doc.RootElement())
  {
    root->QueryIntAttribute("ticks", &ticks);
    root->QueryIntAttribute("halt_after", &halt_after);
    exactly = root->BoolAttribute("exactly", false);
  }

  BehaviorTreeFactory factory;
  factory.registerNodeType<Plan>("Plan");
  factory.registerNodeType<Step>("Step");
  factory.registerNodeType<Cond>("Cond");
  factory.registerNodeType<Hold>("Hold");
  factory.registerNodeType<Say>("Say");
  factory.registerNodeType<Counter>("Counter");
  factory.registerNodeType<AddInts>("AddInts");
  factory.registerNodeType<CheckInt>("CheckInt");
  factory.registerNodeType<Concat>("Concat");
  factory.registerNodeType<SumList>("SumList");
  factory.registerNodeType<Scale>("Scale");
  factory.registerNodeType<Toggle>("Toggle");
  factory.registerScriptingEnum("RED", 0);
  factory.registerScriptingEnum("GREEN", 1);
  factory.registerScriptingEnum("BLUE", 2);

  std::ostringstream out;
  std::string error = "null";
  std::string ticks_json;
  std::string bbs = "{}";
  try
  {
    auto tree = factory.createTreeFromFile(argv[1]);

    std::vector<std::string> events;
    std::vector<TreeNode::StatusChangeSubscriber> subs;
    tree.applyVisitor([&](TreeNode* node) {
      subs.push_back(node->subscribeToStatusChange(
          [&events](TimePoint, const TreeNode& n, NodeStatus prev, NodeStatus now) {
            events.push_back("[" + std::to_string(n.UID()) + "," + quote(n.name()) + "," +
                             quote(toStr(prev)) + "," + quote(toStr(now)) + "]");
          }));
    });

    auto runScript = [&](const char* attr) {
      if(const char* script = doc.RootElement()->Attribute(attr))
      {
        BT::Ast::Environment env = { tree.rootBlackboard(), static_cast<const TreeNode*>(tree.rootNode())->config().enums };
        auto result = BT::ParseScriptAndExecute(env, script);
        if(!result)
        {
          throw RuntimeError(result.error());
        }
      }
    };
    runScript("init");

    for(int i = 1; i <= ticks; i++)
    {
      events.clear();
      std::string status;
      try
      {
        runScript(("pre_" + std::to_string(i)).c_str());
        status = toStr(exactly ? tree.tickExactlyOnce() : tree.tickOnce());
      }
      catch(std::exception& ex)
      {
        error = quote(ex.what());
        break;
      }
      std::string line = "{\"root\":" + quote(status) + ",\"events\":[";
      for(size_t j = 0; j < events.size(); j++)
      {
        line += (j ? "," : "") + events[j];
      }
      ticks_json += std::string(ticks_json.empty() ? "" : ",") + line + "]}";
      if(i == halt_after)
      {
        events.clear();
        tree.haltTree();
        std::string hl = "{\"root\":\"HALT\",\"events\":[";
        for(size_t j = 0; j < events.size(); j++)
        {
          hl += (j ? "," : "") + events[j];
        }
        ticks_json += "," + hl + "]}";
      }
    }
    bbs = "{";
    bool first = true;
    for(const auto& sub : tree.subtrees)
    {
      auto name = sub->instance_name.empty() ? std::string("<root>") : sub->instance_name;
      bbs += std::string(first ? "" : ",") + quote(name) + ":" + dumpBlackboard(sub->blackboard);
      first = false;
    }
    bbs += "}";
  }
  catch(std::exception& ex)
  {
    error = quote(ex.what());
  }
  std::cout << "{\"ticks\":[" << ticks_json << "],\"blackboards\":" << bbs << ",\"error\":" << error
            << "}\n";
  return 0;
}
